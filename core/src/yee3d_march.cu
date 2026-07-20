// SPDX-License-Identifier: Apache-2.0
// ffdtd fused z-march kernel (P1.2, ff-p12-main lane).
//
// One kernel launch per timestep. Each block owns a TX x TY tile of the
// x-y plane and marches k = 0..nz, fusing the H and E updates of the
// whole step in a single pass:
//
//   march position k:  compute H_new(k)   [tile + 1-cell halo, into smem]
//                      compute E_new(k-1) [tile interior, write global]
//                      write   H_new(k-2) [tile interior, from smem]
//
// Race-freedom: E_old/H_old are IMMUTABLE during the pass (full
// ping-pong of both field sets), E_new consumes H_new exclusively from
// the block-local shared pipeline (halo ring recomputed redundantly),
// and each block writes only its own tile interior. Blocks may skew
// arbitrarily.
//
// Traffic model: read E_old x3 + H_old x3, write E_new x3 + H_new x3
// ~= 48 B/cell x halo factor (66x18)/(64x16) = 1.16 -> ~57 B/cell,
// ~16 Gcells/s ceiling on a 936 GB/s RTX 3090 (vs 97 B / 9.6 Gc/s for
// the two-kernel path). Gate: >= 15 Gc/s @ 512^3 on the 3090.
//
// v1 scope: non-periodic (PEC box) only; graded tables + materials
// (incl. PEC eps_r < 0) supported; CPML not wired into this path yet
// (naive kernels remain the CPML/ports engine until P1.3 fuses them).
// Update ranges and wall clamps replicate yee3d.cu exactly; cells the
// naive kernels leave untouched are copied through so the ping-pong
// output arrays are complete.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define FF_CHECK(call)                                                     \
    do {                                                                   \
        cudaError_t err__ = (call);                                        \
        if (err__ != cudaSuccess) {                                        \
            std::fprintf(stderr, "ffmarch CUDA error %s at %s:%d\n",       \
                         cudaGetErrorString(err__), __FILE__, __LINE__);   \
            return (int)err__;                                             \
        }                                                                  \
    } while (0)

namespace {

constexpr int TX = 64;
constexpr int TY = 8;
constexpr int HX_ = TX + 2;   // halo tile extents
constexpr int HY_ = TY + 2;

struct March3D {
    int nx, ny, nz;
    long long n;
    float dt;
    // ping-pong field sets; [0] = current (old), [1] = next (new)
    float *ex[2], *ey[2], *ez[2], *hx[2], *hy[2], *hz[2];
    int cur;
    float *e_x, *e_y, *e_z, *h_x, *h_y, *h_z;  // graded dt/spacing tables
    unsigned char* mat;
    float *ca_tab, *cb_tab;
};

__device__ __forceinline__ long long idx3(int i, int j, int k, int nx, int ny) {
    return (long long)i + (long long)nx * ((long long)j + (long long)ny * k);
}

__device__ __forceinline__ float gread(const float* f, int i, int j, int k,
                                       int nx, int ny, int nz) {
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return 0.f;
    return f[idx3(i, j, k, nx, ny)];
}

// Shared-plane addressing: slot in [0,3), comp in [0,3), local (lx, ly).
__device__ __forceinline__ int sidx(int slot, int comp, int ly, int lx) {
    return ((slot * 3 + comp) * HY_ + ly) * HX_ + lx;
}

struct MarchArgs {
    int nx, ny, nz;
    int chunk;
    float dt;
    const float *ex0, *ey0, *ez0, *hx0, *hy0, *hz0;  // old (read)
    float *ex1, *ey1, *ez1, *hx1, *hy1, *hz1;        // new (write)
    const float *e_x, *e_y, *e_z, *h_x, *h_y, *h_z;
    const unsigned char* mat;
    const float *ca_tab, *cb_tab;
};

__global__ void __launch_bounds__(TX* TY)
march_step(MarchArgs a) {
    extern __shared__ float Hs[];  // 2 slots x 3 comps x HY_ x HX_

    const int ox = blockIdx.x * TX;
    const int oy = blockIdx.y * TY;
    const int tx = threadIdx.x;    // [0, TX)
    const int ty = threadIdx.y;    // [0, TY)
    const int tid = ty * TX + tx;
    const int nx = a.nx, ny = a.ny, nz = a.nz;
    const long long plane = (long long)nx * ny;

    // ---- per-thread k-invariants ------------------------------------
    // interior cell (phase 2/3)
    const int i0 = ox + tx;
    const int j0 = oy + ty;
    const bool in_dom = (i0 < nx) && (j0 < ny);
    const int lx0 = tx + 1, ly0 = ty + 1;
    const float cex = in_dom ? (a.e_x ? a.e_x[i0] : a.dt) : 0.f;
    const float cey = in_dom ? (a.e_y ? a.e_y[j0] : a.dt) : 0.f;
    const bool ok_im = i0 - 1 >= 0, ok_jm = j0 - 1 >= 0;
    const bool top_x = (i0 == nx - 1), top_y = (j0 == ny - 1);
    long long c_e = in_dom ? idx3(i0, j0, 0, nx, ny) : 0;

    // halo-loop cells (phase 1): at most 2 per thread with TY=8
    constexpr int NH = (HX_ * HY_ + TX * TY - 1) / (TX * TY);
    int h_i[NH], h_j[NH], h_lx[NH], h_ly[NH];
    bool h_ok[NH];
    float h_cx[NH], h_cy[NH];
    long long h_c[NH];
    for (int q = 0; q < NH; ++q) {
        const int t = tid + q * TX * TY;
        const bool live = t < HX_ * HY_;
        const int lx = live ? t % HX_ : 0;
        const int ly = live ? t / HX_ : 0;
        const int i = ox + lx - 1;
        const int j = oy + ly - 1;
        h_lx[q] = lx; h_ly[q] = ly;
        h_i[q] = i; h_j[q] = j;
        h_ok[q] = live && i >= 0 && j >= 0 && i < nx && j < ny;
        h_cx[q] = h_ok[q] ? (a.h_x ? a.h_x[i] : a.dt) : 0.f;
        h_cy[q] = h_ok[q] ? (a.h_y ? a.h_y[j] : a.dt) : 0.f;
        h_c[q] = h_ok[q] ? idx3(i, j, 0, nx, ny) : 0;
    }

    const float* __restrict__ ex0 = a.ex0;
    const float* __restrict__ ey0 = a.ey0;
    const float* __restrict__ ez0 = a.ez0;
    const float* __restrict__ hx0 = a.hx0;
    const float* __restrict__ hy0 = a.hy0;
    const float* __restrict__ hz0 = a.hz0;

    float carry_hx = 0.f, carry_hy = 0.f;  // own-cell H(k-1) for E z-terms

    // z-chunking: this block owns E/H planes [k0, k1); one redundant
    // pre-roll H plane at k0-1 seeds the pipeline (E(p) needs only H(p)
    // and H(p-1), so no forward redundancy exists).
    const int k0 = blockIdx.z * a.chunk;
    const int k1 = min(k0 + a.chunk, nz);
    const int kstart = max(k0 - 1, 0);

    for (int k = kstart; k <= k1; ++k) {
        // ---- phase 1: H_new(k) into smem slot k%2 (tile + halo) ------
        if (k < k1 && k < nz) {
            const int slot = k % 2;
            const float chz = a.h_z ? a.h_z[k] : a.dt;
            const bool ok_kp = k + 1 < nz;
            for (int q = 0; q < NH; ++q) {
                float vhx = 0.f, vhy = 0.f, vhz = 0.f;
                if (h_ok[q]) {
                    const int i = h_i[q], j = h_j[q];
                    const long long c = h_c[q] + (long long)k * plane;
                    const bool ok_ip = i + 1 < nx;
                    const bool ok_jp = j + 1 < ny;
                    const float cx = h_cx[q], cy = h_cy[q];
                    const float vex = ex0[c], vey = ey0[c], vez = ez0[c];
                    vhx = __ldcs(hx0 + c);
                    vhy = __ldcs(hy0 + c);
                    vhz = __ldcs(hz0 + c);
                    if (ok_jp && ok_kp)
                        vhx += (ey0[c + plane] - vey) * chz
                             - (ez0[c + nx] - vez) * cy;
                    if (ok_ip && ok_kp)
                        vhy += (ez0[c + 1] - vez) * cx
                             - (ex0[c + plane] - vex) * chz;
                    if (ok_ip && ok_jp)
                        vhz += (ex0[c + nx] - vex) * cy
                             - (ey0[c + 1] - vey) * cx;
                }
                if (h_ok[q] || (tid + q * TX * TY) < HX_ * HY_) {
                    Hs[sidx(slot, 0, h_ly[q], h_lx[q])] = vhx;
                    Hs[sidx(slot, 1, h_ly[q], h_lx[q])] = vhy;
                    Hs[sidx(slot, 2, h_ly[q], h_lx[q])] = vhz;
                }
            }
        }

        // ---- phase 2: E_new(k-1) interior; phase 3: flush H_new(k-1) --
        // (no barrier needed above: phase 1 writes slot k%2, phase 2
        // reads slot (k-1)%2; the end-of-iteration barrier orders the
        // slot handoff between planes)
        if (k == k0 && k0 > 0 && in_dom) {
            const int sp = (k0 - 1) % 2;   // carry-only seed from pre-roll
            carry_hx = Hs[sidx(sp, 0, ly0, lx0)];
            carry_hy = Hs[sidx(sp, 1, ly0, lx0)];
        }
        if (k >= k0 + 1 && in_dom) {
            const int kk = k - 1;
            const int s1 = kk % 2;
            const long long c = c_e + (long long)kk * plane;
            const bool ok_km = kk - 1 >= 0;
            const bool top_z = (kk == nz - 1);
            const float cez = a.e_z ? a.e_z[kk] : a.dt;
            float ca = 1.f, cb = 1.f;
            if (a.mat) {
                const unsigned char m = a.mat[c];
                ca = a.ca_tab[m];
                cb = a.cb_tab[m];
            }
            const float hx_c = Hs[sidx(s1, 0, ly0, lx0)];
            const float hy_c = Hs[sidx(s1, 1, ly0, lx0)];
            const float hz_c = Hs[sidx(s1, 2, ly0, lx0)];

            float ex_n = ex0[c], ey_n = ey0[c], ez_n = ez0[c];
            if (ok_jm && ok_km && !top_y && !top_z && !top_x) {
                const float v = (hz_c - Hs[sidx(s1, 2, ly0 - 1, lx0)]) * cey
                              - (hy_c - carry_hy) * cez;
                ex_n = ca * ex_n + cb * v;
            }
            if (ok_im && ok_km && !top_x && !top_z && !top_y) {
                const float v = (hx_c - carry_hx) * cez
                              - (hz_c - Hs[sidx(s1, 2, ly0, lx0 - 1)]) * cex;
                ey_n = ca * ey_n + cb * v;
            }
            if (ok_im && ok_jm && !top_x && !top_y && !top_z) {
                const float v = (hy_c - Hs[sidx(s1, 1, ly0, lx0 - 1)]) * cex
                              - (hx_c - Hs[sidx(s1, 0, ly0 - 1, lx0)]) * cey;
                ez_n = ca * ez_n + cb * v;
            }
            __stcs(a.ex1 + c, ex_n);
            __stcs(a.ey1 + c, ey_n);
            __stcs(a.ez1 + c, ez_n);
            carry_hx = hx_c;
            carry_hy = hy_c;
            __stcs(a.hx1 + c, hx_c);
            __stcs(a.hy1 + c, hy_c);
            __stcs(a.hz1 + c, hz_c);
        }
        __syncthreads();
    }
}

__global__ void add_source_march(float* field, long long idx, float v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) field[idx] += v;
}

}  // namespace

extern "C" {

typedef struct March3D ffm3d_ctx;

int ff_march3d_create(ffm3d_ctx** out, int nx, int ny, int nz, float courant) {
    if (!out || nx < 3 || ny < 3 || nz < 3) return -1;
    March3D* g = (March3D*)std::calloc(1, sizeof(March3D));
    g->nx = nx; g->ny = ny; g->nz = nz;
    g->n = (long long)nx * ny * nz;
    g->dt = courant / sqrtf(3.0f);
    size_t bytes = (size_t)g->n * sizeof(float);
    float** fields[12] = {&g->ex[0], &g->ey[0], &g->ez[0],
                          &g->hx[0], &g->hy[0], &g->hz[0],
                          &g->ex[1], &g->ey[1], &g->ez[1],
                          &g->hx[1], &g->hy[1], &g->hz[1]};
    for (int f = 0; f < 12; ++f) {
        if (cudaMalloc(fields[f], bytes) != cudaSuccess) {
            for (int q = 0; q < f; ++q) cudaFree(*fields[q]);
            std::free(g);
            return -2;
        }
        cudaMemset(*fields[f], 0, bytes);
    }
    g->cur = 0;
    *out = g;
    return 0;
}

int ff_march3d_set_dt(ffm3d_ctx* g, float dt) {
    if (!g || dt <= 0.f || dt > 1.f) return -1;
    g->dt = dt;
    return 0;
}

int ff_march3d_set_graded(ffm3d_ctx* g,
                          const float* de_x, const float* de_y, const float* de_z,
                          const float* dh_x, const float* dh_y, const float* dh_z) {
    struct { float** dst; const float* src; int n; } maps[6] = {
        {&g->e_x, de_x, g->nx}, {&g->e_y, de_y, g->ny}, {&g->e_z, de_z, g->nz},
        {&g->h_x, dh_x, g->nx}, {&g->h_y, dh_y, g->ny}, {&g->h_z, dh_z, g->nz}};
    for (auto& m : maps) {
        if (!m.src) continue;
        float* tmp = (float*)std::malloc(m.n * sizeof(float));
        for (int i = 0; i < m.n; ++i) tmp[i] = g->dt / m.src[i];
        if (*m.dst == nullptr) FF_CHECK(cudaMalloc(m.dst, m.n * sizeof(float)));
        FF_CHECK(cudaMemcpy(*m.dst, tmp, m.n * sizeof(float),
                            cudaMemcpyHostToDevice));
        std::free(tmp);
    }
    return 0;
}

int ff_march3d_set_materials(ffm3d_ctx* g, const unsigned char* mat,
                             const float* eps_r, const float* kappa_norm,
                             int n_mats) {
    if (!mat || !eps_r || n_mats < 1 || n_mats > 256) return -1;
    FF_CHECK(cudaMalloc(&g->mat, (size_t)g->n));
    FF_CHECK(cudaMemcpy(g->mat, mat, (size_t)g->n, cudaMemcpyHostToDevice));
    float ca[256] = {0}, cb[256] = {0};
    for (int m = 0; m < n_mats; ++m) {
        if (eps_r[m] < 0.f) { ca[m] = 0.f; cb[m] = 0.f; continue; }
        float k = kappa_norm ? kappa_norm[m] : 0.f;
        ca[m] = (1.f - k) / (1.f + k);
        cb[m] = 1.f / (eps_r[m] * (1.f + k));
    }
    FF_CHECK(cudaMalloc(&g->ca_tab, 256 * sizeof(float)));
    FF_CHECK(cudaMalloc(&g->cb_tab, 256 * sizeof(float)));
    FF_CHECK(cudaMemcpy(g->ca_tab, ca, sizeof(ca), cudaMemcpyHostToDevice));
    FF_CHECK(cudaMemcpy(g->cb_tab, cb, sizeof(cb), cudaMemcpyHostToDevice));
    return 0;
}

static void fill_args(March3D* g, MarchArgs* a) {
    int c = g->cur, n = 1 - g->cur;
    a->nx = g->nx; a->ny = g->ny; a->nz = g->nz; a->dt = g->dt;
    a->ex0 = g->ex[c]; a->ey0 = g->ey[c]; a->ez0 = g->ez[c];
    a->hx0 = g->hx[c]; a->hy0 = g->hy[c]; a->hz0 = g->hz[c];
    a->ex1 = g->ex[n]; a->ey1 = g->ey[n]; a->ez1 = g->ez[n];
    a->hx1 = g->hx[n]; a->hy1 = g->hy[n]; a->hz1 = g->hz[n];
    a->e_x = g->e_x; a->e_y = g->e_y; a->e_z = g->e_z;
    a->h_x = g->h_x; a->h_y = g->h_y; a->h_z = g->h_z;
    a->mat = g->mat; a->ca_tab = g->ca_tab; a->cb_tab = g->cb_tab;
}

int ff_march3d_step(ffm3d_ctx* g, int nsteps, int src_comp, int src_i,
                    int src_j, int src_k, const float* src_wave) {
    dim3 block(TX, TY);
    int gx = (g->nx + TX - 1) / TX, gy = (g->ny + TY - 1) / TY;
    // pick the chunk count that best fills resident-block wave slots
    // while keeping the 1-plane pre-roll overhead small
    int sm = 82;
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
    const int slots = sm * 3;   // 3 resident blocks/SM (512 thr, 16KB smem)
    int best_c = 1;
    double best = 0.0;
    for (int c = 1; c <= 16 && g->nz / c >= 16; ++c) {
        long long b = (long long)gx * gy * c;
        double util = (double)b / (((b + slots - 1) / slots) * (double)slots);
        double ovh = 1.0 + (c > 1 ? (double)c / g->nz : 0.0);
        if (util / ovh > best) { best = util / ovh; best_c = c; }
    }
    int chunk = (g->nz + best_c - 1) / best_c;
    dim3 grid(gx, gy, (g->nz + chunk - 1) / chunk);
    size_t smem = 2ull * 3 * HY_ * HX_ * sizeof(float);
    for (int t = 0; t < nsteps; ++t) {
        MarchArgs a;
        fill_args(g, &a);
        a.chunk = chunk;
        march_step<<<grid, block, smem>>>(a);
        g->cur = 1 - g->cur;  // new becomes current
        if (src_wave && src_i >= 0) {
            float* comps[6] = {g->ex[g->cur], g->ey[g->cur], g->ez[g->cur],
                               g->hx[g->cur], g->hy[g->cur], g->hz[g->cur]};
            long long sidx_ = (long long)src_i + (long long)g->nx *
                              ((long long)src_j + (long long)g->ny * src_k);
            add_source_march<<<1, 1>>>(comps[src_comp], sidx_, src_wave[t]);
        }
    }
    FF_CHECK(cudaGetLastError());
    FF_CHECK(cudaDeviceSynchronize());
    return 0;
}

int ff_march3d_read(ffm3d_ctx* g, int comp, float* host_out) {
    if (comp < 0 || comp > 5) return -1;
    float* comps[6] = {g->ex[g->cur], g->ey[g->cur], g->ez[g->cur],
                       g->hx[g->cur], g->hy[g->cur], g->hz[g->cur]};
    FF_CHECK(cudaMemcpy(host_out, comps[comp], (size_t)g->n * sizeof(float),
                        cudaMemcpyDeviceToHost));
    return 0;
}

double ff_march3d_bench(int nx, int ny, int nz, int nsteps) {
    ffm3d_ctx* g = nullptr;
    if (ff_march3d_create(&g, nx, ny, nz, 0.98f) != 0) return -1.0;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    ff_march3d_step(g, 8, -1, -1, -1, -1, nullptr);
    cudaEventRecord(a);
    ff_march3d_step(g, nsteps, -1, -1, -1, -1, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    double mcps = (double)g->n * nsteps / (ms * 1e-3) / 1e6;
    void ff_march3d_destroy(ffm3d_ctx*);
    ff_march3d_destroy(g);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return mcps;
}

void ff_march3d_destroy(ffm3d_ctx* g) {
    if (!g) return;
    for (int s = 0; s < 2; ++s) {
        float* ptrs[] = {g->ex[s], g->ey[s], g->ez[s],
                         g->hx[s], g->hy[s], g->hz[s]};
        for (float* p : ptrs)
            if (p) cudaFree(p);
    }
    float* tabs[] = {g->e_x, g->e_y, g->e_z, g->h_x, g->h_y, g->h_z,
                     g->ca_tab, g->cb_tab};
    for (float* p : tabs)
        if (p) cudaFree(p);
    if (g->mat) cudaFree(g->mat);
    std::free(g);
}

}  // extern "C"
