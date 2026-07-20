// SPDX-License-Identifier: Apache-2.0
// Surface-impedance (SIBC) conductor sheets for the naive engine
// (P1.2, ff-p12-main). z-normal one-cell sheets (PCB copper).
//
// Per sheet cell c (E nodes ON the sheet plane), after update_e:
//     Jsx = Hy[c - plane] - Hy[c]        (below minus above)
//     Jsy = Hx[c - plane] - Hx[c]
//     Ex[c] = +(zs0 Jsx - sum_q psi_x_q); psi_x_q <- A_q psi + B_q Jsx
//     Ey[c] = -(zs0 Jsy - sum_q psi_y_q); psi_y_q <- A_q psi + B_q Jsy
// Signs follow Leontovich E_t = Zs (n_hat x H) in the kernel's
// (Maxwell-correct) field convention. CAUTION: the first 2D validation
// study hand-rolled an H update with the curl sign flipped, "validated"
// the opposite signs, and the CUDA port then GAINED - the energy-decay
// gate in tests/test_cuda_sibc.py is the tripwire that caught it and
// guards any future regression. One formula serves single-face
// (ground-plane) and two-face (trace) sheets by superposition of the
// H-jump; the thin-sheet total-current approximation is documented in
// pyff/sibc.py (v1: faces share one E_t).
//
// Composition: ff_sibc_apply(ctx) after each public ff_yee3d_step, same
// driver pattern as ff_debye_pre/post. Sheet cells' material must be
// VACUUM/dielectric (NOT PEC) - the override replaces the Yee value.

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define FF_CHECK(call)                                                     \
    do {                                                                   \
        cudaError_t err__ = (call);                                        \
        if (err__ != cudaSuccess) {                                        \
            std::fprintf(stderr, "ffsibc CUDA error %s at %s:%d\n",        \
                         cudaGetErrorString(err__), __FILE__, __LINE__);   \
            return (int)err__;                                             \
        }                                                                  \
    } while (0)

extern "C" {
int ff_yee3d_get_fields(void*, float**, float**, float**, float**, float**,
                        float**);
int ff_yee3d_get_meta(void*, int*, int*, int*, float*);
}

namespace {

constexpr int MAXP = 12;

struct SibcCtx {
    float *ex, *ey, *hx, *hy;   // borrowed device pointers
    long long plane;
    long long* cells;           // device, ncells (absolute cell indices)
    int ncells, np;
    float zs0;
    float A[MAXP], B[MAXP];     // host copies baked into kernel args
    float* psi;                 // device: 2 comps x np x ncells
};

struct SibcArgs {
    float *ex, *ey, *hx, *hy;
    long long plane;
    const long long* cells;
    int ncells, np;
    float zs0;
    float A[MAXP], B[MAXP];
    float* psi;
};

__global__ void sibc_apply(SibcArgs a) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= a.ncells) return;
    const long long c = a.cells[t];
    const long long cb = c - a.plane;

    const float jsx = a.hy[cb] - a.hy[c];
    const float jsy = a.hx[cb] - a.hx[c];

    float sx = 0.f, sy = 0.f;
    for (int q = 0; q < a.np; ++q) {
        float* px = a.psi + ((long long)q * 2) * a.ncells + t;
        float* py = a.psi + ((long long)q * 2 + 1) * a.ncells + t;
        sx += *px;
        sy += *py;
        *px = a.A[q] * *px + a.B[q] * jsx;
        *py = a.A[q] * *py + a.B[q] * jsy;
    }
    a.ex[c] = +(a.zs0 * jsx - sx);
    a.ey[c] = -(a.zs0 * jsy - sy);
}

}  // namespace

extern "C" {

int ff_sibc_create(void** out, void* yee_ctx, const long long* cells,
                   int ncells, float zs0, const float* A, const float* B,
                   int npoles) {
    if (!out || !yee_ctx || !cells || ncells < 1 || npoles < 1 ||
        npoles > MAXP)
        return -1;
    SibcCtx* s = (SibcCtx*)std::calloc(1, sizeof(SibcCtx));
    float *ez, *hz;
    int nx, ny, nz;
    float dt;
    if (ff_yee3d_get_fields(yee_ctx, &s->ex, &s->ey, &ez, &s->hx, &s->hy,
                            &hz) ||
        ff_yee3d_get_meta(yee_ctx, &nx, &ny, &nz, &dt)) {
        std::free(s);
        return -2;
    }
    s->plane = (long long)nx * ny;
    s->ncells = ncells;
    s->np = npoles;
    s->zs0 = zs0;
    for (int q = 0; q < npoles; ++q) {
        s->A[q] = A[q];
        s->B[q] = B[q];
    }
    FF_CHECK(cudaMalloc(&s->cells, (size_t)ncells * sizeof(long long)));
    FF_CHECK(cudaMemcpy(s->cells, cells, (size_t)ncells * sizeof(long long),
                        cudaMemcpyHostToDevice));
    size_t pb = (size_t)2 * npoles * ncells * sizeof(float);
    FF_CHECK(cudaMalloc(&s->psi, pb));
    FF_CHECK(cudaMemset(s->psi, 0, pb));
    *out = s;
    return 0;
}

int ff_sibc_apply(void* ctx) {
    SibcCtx* s = (SibcCtx*)ctx;
    SibcArgs a;
    a.ex = s->ex; a.ey = s->ey; a.hx = s->hx; a.hy = s->hy;
    a.plane = s->plane;
    a.cells = s->cells;
    a.ncells = s->ncells;
    a.np = s->np;
    a.zs0 = s->zs0;
    for (int q = 0; q < s->np; ++q) {
        a.A[q] = s->A[q];
        a.B[q] = s->B[q];
    }
    a.psi = s->psi;
    int grid = (s->ncells + 255) / 256;
    sibc_apply<<<grid, 256>>>(a);
    return (int)cudaGetLastError();
}

// Test driver: hooks around the public Yee step, with a probe.
int ff_sibc_run_probe(void* ctx, void* yee_ctx, int nsteps, int src_comp,
                      int si, int sj, int sk, const float* src_wave,
                      int probe_comp, int pi, int pj, int pk,
                      float* probe_out) {
    extern int ff_yee3d_step(void*, int, int, int, int, int, const float*);
    SibcCtx* s = (SibcCtx*)ctx;
    float* f[6];
    if (ff_yee3d_get_fields(yee_ctx, &f[0], &f[1], &f[2], &f[3], &f[4],
                            &f[5]))
        return -1;
    int nx, ny, nz;
    float dt;
    ff_yee3d_get_meta(yee_ctx, &nx, &ny, &nz, &dt);
    long long pidx = (long long)pi + (long long)nx *
                     ((long long)pj + (long long)ny * pk);
    for (int t = 0; t < nsteps; ++t) {
        int rc = ff_yee3d_step(yee_ctx, 1, src_comp, si, sj, sk,
                               src_wave ? src_wave + t : nullptr);
        if (rc) return rc;
        rc = ff_sibc_apply(ctx);
        if (rc) return rc;
        FF_CHECK(cudaMemcpy(probe_out + t, f[probe_comp] + pidx,
                            sizeof(float), cudaMemcpyDeviceToHost));
    }
    FF_CHECK(cudaDeviceSynchronize());
    return 0;
}

void ff_sibc_destroy(void* ctx) {
    SibcCtx* s = (SibcCtx*)ctx;
    if (!s) return;
    if (s->cells) cudaFree(s->cells);
    if (s->psi) cudaFree(s->psi);
    std::free(s);
}

}  // extern "C"

// ---- v2: face-split SIBC --------------------------------------------
// The v1 shared-E_t sheet overcounts two-face trace loss (measured
// 1.32x Wheeler on MSL; mechanism Zs(Jb+Jt)^2 vs Zs(Jb^2+Jt^2)).
// v2: sheet cells are PEC in the material map (E_t pinned 0 by
// ca=cb=0); each ADJACENT H plane gets its own Leontovich damping -
// the curl term the PEC update dropped is restored with the face's
// true E_t = -/+ Zs (x) H_face (recursive convolution per face):
//   Hy(above,ks):   dHy += -cz * (zs0 Hy - sum psi)   [top face]
//   Hy(below,ks-1): dHy += -cz * (zs0 Hy - sum psi)   [bottom face]
//   Hx(above/below): mirrored signs per the v1-validated tangential
// Faces decouple; single-face configs reduce to v1's validated
// behavior. cz = dt/dz_local at the face's half-cell (host-supplied).

extern "C" {

namespace {

struct Sibc2Ctx {
    float *hx, *hy;
    long long plane;
    long long* cells;           // sheet-plane cell indices (k = ks)
    float* czt;                 // per-cell dt/dz at top face
    float* czb;                 // per-cell dt/dz at bottom face
    int ncells, np;
    float zs0;
    float A[12], B[12];
    float *dA, *dB;             // device pole tables
    float* psi;                 // 4 faces-comps x np x ncells
};

}  // namespace

__global__ void sibc2_apply_k(float* hx, float* hy, long long plane,
                              const long long* cells, const float* czt,
                              const float* czb, int ncells, int np,
                              float zs0, const float* Ac, const float* Bc,
                              float* psi) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ncells) return;
    const long long c = cells[t];      // H cells at ks (above face)
    const long long cb = c - plane;    // H cells at ks-1 (below face)

    // face H values (post-update_h)
    const float hy_a = hy[c], hy_b = hy[cb];
    const float hx_a = hx[c], hx_b = hx[cb];
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int q = 0; q < np; ++q) {
        float* p0 = psi + ((long long)q * 4 + 0) * ncells + t;
        float* p1 = psi + ((long long)q * 4 + 1) * ncells + t;
        float* p2 = psi + ((long long)q * 4 + 2) * ncells + t;
        float* p3 = psi + ((long long)q * 4 + 3) * ncells + t;
        s0 += *p0; s1 += *p1; s2 += *p2; s3 += *p3;
        *p0 = Ac[q] * *p0 + Bc[q] * hy_a;
        *p1 = Ac[q] * *p1 + Bc[q] * hy_b;
        *p2 = Ac[q] * *p2 + Bc[q] * hx_a;
        *p3 = Ac[q] * *p3 + Bc[q] * hx_b;
    }
    hy[c]  -= czt[t] * (zs0 * hy_a - s0);
    hy[cb] -= czb[t] * (zs0 * hy_b - s1);
    hx[c]  -= czt[t] * (zs0 * hx_a - s2);
    hx[cb] -= czb[t] * (zs0 * hx_b - s3);
}

int ff_sibc2_create(void** out, void* yee_ctx, const long long* cells,
                    const float* cz_top, const float* cz_bot, int ncells,
                    float zs0, const float* A, const float* B, int npoles) {
    if (!out || !yee_ctx || !cells || ncells < 1 || npoles < 1 ||
        npoles > 12)
        return -1;
    Sibc2Ctx* s = (Sibc2Ctx*)std::calloc(1, sizeof(Sibc2Ctx));
    float *ex, *ey, *ez, *hz;
    int nx, ny, nz;
    float dt;
    if (ff_yee3d_get_fields(yee_ctx, &ex, &ey, &ez, &s->hx, &s->hy, &hz) ||
        ff_yee3d_get_meta(yee_ctx, &nx, &ny, &nz, &dt)) {
        std::free(s);
        return -2;
    }
    s->plane = (long long)nx * ny;
    s->ncells = ncells;
    s->np = npoles;
    s->zs0 = zs0;
    for (int q = 0; q < npoles; ++q) {
        s->A[q] = A[q];
        s->B[q] = B[q];
    }
    if (cudaMalloc(&s->cells, (size_t)ncells * 8) != cudaSuccess ||
        cudaMalloc(&s->czt, (size_t)ncells * 4) != cudaSuccess ||
        cudaMalloc(&s->czb, (size_t)ncells * 4) != cudaSuccess)
        return -3;
    cudaMemcpy(s->cells, cells, (size_t)ncells * 8,
               cudaMemcpyHostToDevice);
    cudaMemcpy(s->czt, cz_top, (size_t)ncells * 4,
               cudaMemcpyHostToDevice);
    cudaMemcpy(s->czb, cz_bot, (size_t)ncells * 4,
               cudaMemcpyHostToDevice);
    size_t pb = (size_t)4 * npoles * ncells * sizeof(float);
    FF_CHECK(cudaMalloc(&s->psi, pb));
    cudaMemset(s->psi, 0, pb);
    FF_CHECK(cudaMalloc(&s->dA, npoles * 4));
    FF_CHECK(cudaMalloc(&s->dB, npoles * 4));
    cudaMemcpy(s->dA, A, npoles * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(s->dB, B, npoles * 4, cudaMemcpyHostToDevice);
    *out = s;
    return 0;
}

int ff_sibc2_apply(void* ctx) {
    Sibc2Ctx* s = (Sibc2Ctx*)ctx;
    int grid = (s->ncells + 255) / 256;
    sibc2_apply_k<<<grid, 256>>>(s->hx, s->hy, s->plane, s->cells, s->czt,
                                 s->czb, s->ncells, s->np, s->zs0, s->dA,
                                 s->dB, s->psi);
    return (int)cudaGetLastError();
}

int ff_sibc2_run_probe(void* ctx, void* yee_ctx, int nsteps, int src_comp,
                       int si, int sj, int sk, const float* src_wave,
                       int probe_comp, int pi, int pj, int pk,
                       float* probe_out) {
    extern int ff_yee3d_step(void*, int, int, int, int, int, const float*);
    float* f[6];
    if (ff_yee3d_get_fields(yee_ctx, &f[0], &f[1], &f[2], &f[3], &f[4],
                            &f[5]))
        return -1;
    int nx, ny, nz;
    float dt;
    ff_yee3d_get_meta(yee_ctx, &nx, &ny, &nz, &dt);
    long long pidx = (long long)pi + (long long)nx *
                     ((long long)pj + (long long)ny * pk);
    for (int t = 0; t < nsteps; ++t) {
        int rc = ff_yee3d_step(yee_ctx, 1, src_comp, si, sj, sk,
                               src_wave ? src_wave + t : nullptr);
        if (rc) return rc;
        rc = ff_sibc2_apply(ctx);
        if (rc) return rc;
        FF_CHECK(cudaMemcpy(probe_out + t, f[probe_comp] + pidx,
                            sizeof(float), cudaMemcpyDeviceToHost));
    }
    FF_CHECK(cudaDeviceSynchronize());
    return 0;
}

// Hybrid thin-sheet runner: E_t pinned by a near-PEC v1 sheet (pin_ctx)
// + per-face damping (damp_ctx). This composition measured alpha within
// 2.1% of Wheeler on the MSL gate (v1 alone: +32%, PEC-cell v2: +22%).
int ff_sibc_hybrid_run_probe(void* pin_ctx, void* damp_ctx, void* yee_ctx,
                             int nsteps, int src_comp, int si, int sj,
                             int sk, const float* src_wave, int probe_comp,
                             int pi, int pj, int pk, float* probe_out) {
    extern int ff_yee3d_step(void*, int, int, int, int, int, const float*);
    float* f[6];
    if (ff_yee3d_get_fields(yee_ctx, &f[0], &f[1], &f[2], &f[3], &f[4],
                            &f[5]))
        return -1;
    int nx, ny, nz;
    float dt;
    ff_yee3d_get_meta(yee_ctx, &nx, &ny, &nz, &dt);
    long long pidx = (long long)pi + (long long)nx *
                     ((long long)pj + (long long)ny * pk);
    for (int t = 0; t < nsteps; ++t) {
        int rc = ff_yee3d_step(yee_ctx, 1, src_comp, si, sj, sk,
                               src_wave ? src_wave + t : nullptr);
        if (rc) return rc;
        rc = ff_sibc2_apply(damp_ctx);
        if (rc) return rc;
        rc = ff_sibc_apply(pin_ctx);
        if (rc) return rc;
        FF_CHECK(cudaMemcpy(probe_out + t, f[probe_comp] + pidx,
                            sizeof(float), cudaMemcpyDeviceToHost));
    }
    FF_CHECK(cudaDeviceSynchronize());
    return 0;
}

// Hybrid runner with optional v3 edge ctx (NULL = v2-only, identical
// to ff_sibc_hybrid_run_probe).
int ff_sibc_hybrid3_run_probe(void* pin_ctx, void* damp_ctx,
                              void* edge_ctx, void* yee_ctx, int nsteps,
                              int src_comp, int si, int sj, int sk,
                              const float* src_wave, int probe_comp,
                              int pi, int pj, int pk, float* probe_out) {
    extern int ff_yee3d_step(void*, int, int, int, int, int, const float*);
    extern int ff_sibc3_apply(void*);
    float* f[6];
    if (ff_yee3d_get_fields(yee_ctx, &f[0], &f[1], &f[2], &f[3], &f[4],
                            &f[5]))
        return -1;
    int nx, ny, nz;
    float dt;
    ff_yee3d_get_meta(yee_ctx, &nx, &ny, &nz, &dt);
    long long pidx = (long long)pi + (long long)nx *
                     ((long long)pj + (long long)ny * pk);
    for (int t = 0; t < nsteps; ++t) {
        int rc = ff_yee3d_step(yee_ctx, 1, src_comp, si, sj, sk,
                               src_wave ? src_wave + t : nullptr);
        if (rc) return rc;
        rc = ff_sibc2_apply(damp_ctx);
        if (rc) return rc;
        if (edge_ctx) {
            rc = ff_sibc3_apply(edge_ctx);
            if (rc) return rc;
        }
        rc = ff_sibc_apply(pin_ctx);
        if (rc) return rc;
        FF_CHECK(cudaMemcpy(probe_out + t, f[probe_comp] + pidx,
                            sizeof(float), cudaMemcpyDeviceToHost));
    }
    FF_CHECK(cudaDeviceSynchronize());
    return 0;
}

void ff_sibc2_destroy(void* ctx) {
    Sibc2Ctx* s = (Sibc2Ctx*)ctx;
    if (!s) return;
    cudaFree(s->cells);
    cudaFree(s->czt);
    cudaFree(s->czb);
    cudaFree(s->psi);
    cudaFree(s->dA);
    cudaFree(s->dB);
    std::free(s);
}

}  // extern "C"

// ---- v3: edge-column damping ----------------------------------------
// The resonator-Q instrument showed v2 (face-split) reads ~0.75x
// Wheeler: z-normal faces are damped but the strip's SIDE EDGES -
// where crowding concentrates the current - are not. v3 damps Hz at
// the edge-adjacent columns (both z sides of the sheet plane) with the
// same sqrt(f) recursive convolution, scaled by one edge-strength
// gamma (physically ~ effective edge surface / cell). gamma is
// CALIBRATED against the resonator; the falsifiable check is that a
// single gamma must close BOTH resonator lengths (frequency-flat).

extern "C" {

namespace {

struct Sibc3Ctx {
    float* hz;
    long long plane;
    long long* cells;         // Hz cell indices at the sheet plane
    float* cyl;               // per-cell gamma * dt/dy_local
    int ncells, np;
    float zs0;
    float *dA, *dB;
    float* psi;               // 2 zsides x np x ncells
};

}  // namespace

__global__ void sibc3_apply_k(float* hz, long long plane,
                              const long long* cells, const float* cyl,
                              int ncells, int np, float zs0,
                              const float* A, const float* B, float* psi) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ncells) return;
    const long long c = cells[t];       // Hz at (edge col, ks)
    const long long cb = c - plane;     // Hz at (edge col, ks-1)
    const float ha = hz[c], hb = hz[cb];
    float sa = 0.f, sb = 0.f;
    for (int q = 0; q < np; ++q) {
        float* pa = psi + ((long long)q * 2) * ncells + t;
        float* pb = psi + ((long long)q * 2 + 1) * ncells + t;
        sa += *pa;
        sb += *pb;
        *pa = A[q] * *pa + B[q] * ha;
        *pb = A[q] * *pb + B[q] * hb;
    }
    hz[c] -= cyl[t] * (zs0 * ha - sa);
    hz[cb] -= cyl[t] * (zs0 * hb - sb);
}

int ff_sibc3_create(void** out, void* yee_ctx, const long long* cells,
                    const float* cyl, int ncells, float zs0,
                    const float* A, const float* B, int npoles) {
    if (!out || !yee_ctx || !cells || ncells < 1 || npoles < 1 ||
        npoles > 12)
        return -1;
    Sibc3Ctx* s = (Sibc3Ctx*)std::calloc(1, sizeof(Sibc3Ctx));
    float *ex, *ey, *ez, *hx, *hy;
    int nx, ny, nz;
    float dt;
    if (ff_yee3d_get_fields(yee_ctx, &ex, &ey, &ez, &hx, &hy, &s->hz) ||
        ff_yee3d_get_meta(yee_ctx, &nx, &ny, &nz, &dt)) {
        std::free(s);
        return -2;
    }
    s->plane = (long long)nx * ny;
    s->ncells = ncells;
    s->np = npoles;
    s->zs0 = zs0;
    FF_CHECK(cudaMalloc(&s->cells, (size_t)ncells * 8));
    FF_CHECK(cudaMalloc(&s->cyl, (size_t)ncells * 4));
    cudaMemcpy(s->cells, cells, (size_t)ncells * 8,
               cudaMemcpyHostToDevice);
    cudaMemcpy(s->cyl, cyl, (size_t)ncells * 4, cudaMemcpyHostToDevice);
    FF_CHECK(cudaMalloc(&s->dA, npoles * 4));
    FF_CHECK(cudaMalloc(&s->dB, npoles * 4));
    cudaMemcpy(s->dA, A, npoles * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(s->dB, B, npoles * 4, cudaMemcpyHostToDevice);
    size_t pb = (size_t)2 * npoles * ncells * 4;
    FF_CHECK(cudaMalloc(&s->psi, pb));
    cudaMemset(s->psi, 0, pb);
    *out = s;
    return 0;
}

int ff_sibc3_apply(void* ctx) {
    Sibc3Ctx* s = (Sibc3Ctx*)ctx;
    int grid = (s->ncells + 255) / 256;
    sibc3_apply_k<<<grid, 256>>>(s->hz, s->plane, s->cells, s->cyl,
                                 s->ncells, s->np, s->zs0, s->dA, s->dB,
                                 s->psi);
    return (int)cudaGetLastError();
}

void ff_sibc3_destroy(void* ctx) {
    Sibc3Ctx* s = (Sibc3Ctx*)ctx;
    if (!s) return;
    cudaFree(s->cells);
    cudaFree(s->cyl);
    cudaFree(s->dA);
    cudaFree(s->dB);
    cudaFree(s->psi);
    std::free(s);
}

}  // extern "C"
