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
