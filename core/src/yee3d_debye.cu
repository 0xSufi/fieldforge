// SPDX-License-Identifier: Apache-2.0
// Multi-pole Debye dispersion for the naive engine (P1.2, ff-p12-main).
//
// Physics per pole p (normalized units, see pyff/debye.py):
//     tau_p dP_p/dt + P_p = d_p E     => eps(w) = eps_inf + sum_p d_p/(1+jw tau_p)
// Trapezoidal exponential integrator (validated in 1D NumPy: plane-wave
// alpha within 1.6% of the fit's analytic dispersion; 'post'/'pre'
// first-order couplings measured 5-8% and were rejected):
//     P_p <- A_p P_p + C_p * (E^n + E^{n+1})/2,
//     E   <- E - (1/eps_inf) sum_p deltaP_p
// E^n comes from a slab snapshot taken BEFORE the Yee step.
//
// Composition contract (matches yee3d_ports.cu's driver pattern):
//     ff_debye_pre(dctx);            // before ff_yee3d_step(ctx, 1, ...)
//     ff_yee3d_step(ctx, 1, ...);
//     ff_debye_post(dctx);           // after (sees CPML + source applied)
// Storage: P is npoles x 3 x slab + snapshot 3 x slab, slab = z in
// [z0, z1). Only cells whose material index == mat_id are dispersive;
// their base material must carry eps_r = eps_inf (the Yee update
// handles the instantaneous response, the poles add the rest).

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define FF_CHECK(call)                                                     \
    do {                                                                   \
        cudaError_t err__ = (call);                                        \
        if (err__ != cudaSuccess) {                                        \
            std::fprintf(stderr, "ffdebye CUDA error %s at %s:%d\n",       \
                         cudaGetErrorString(err__), __FILE__, __LINE__);   \
            return (int)err__;                                             \
        }                                                                  \
    } while (0)

extern "C" {
int ff_yee3d_get_fields(void*, float**, float**, float**, float**, float**,
                        float**);
int ff_yee3d_get_meta(void*, int*, int*, int*, float*);
int ff_yee3d_get_material_map(void*, unsigned char**);
int ff_yee3d_step(void*, int, int, int, int, int, const float*);
}

namespace {

constexpr int MAXP = 16;

struct DebyeCtx {
    float *ex, *ey, *ez;       // device field pointers (borrowed)
    unsigned char* mat;        // borrowed
    int nx, ny, nz, z0, z1;
    long long plane, slab;
    int mat_id, np;
    float inv_einf;
    float *dA, *dC;            // device pole coefficients [np]
    float* P;                  // np * 3 * slab
    float* snap;               // 3 * slab
};

__global__ void snap_e(DebyeCtx d) {
    long long t0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long s = t0; s < d.slab; s += stride) {
        long long c = s + (long long)d.z0 * d.plane;
        d.snap[s] = d.ex[c];
        d.snap[s + d.slab] = d.ey[c];
        d.snap[s + 2 * d.slab] = d.ez[c];
    }
}

__global__ void correct_e(DebyeCtx d) {
    long long t0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long s = t0; s < d.slab; s += stride) {
        long long c = s + (long long)d.z0 * d.plane;
        if (d.mat[c] != d.mat_id) continue;
        float* e[3] = {d.ex, d.ey, d.ez};
        for (int q = 0; q < 3; ++q) {
            const float emid = 0.5f * (d.snap[s + (long long)q * d.slab]
                                       + e[q][c]);
            float acc = 0.f;
            for (int p = 0; p < d.np; ++p) {
                float* Pp = d.P + ((long long)p * 3 + q) * d.slab;
                const float pn = d.dA[p] * Pp[s] + d.dC[p] * emid;
                acc += pn - Pp[s];
                Pp[s] = pn;
            }
            e[q][c] -= d.inv_einf * acc;
        }
    }
}

int launch_dims(long long n, int* grid) {
    long long want = (n + 255) / 256;
    *grid = want > 1048576 ? 1048576 : (int)want;
    return 256;
}

}  // namespace

extern "C" {

int ff_debye_create(void** out, void* yee_ctx, int z0, int z1, int mat_id,
                    float eps_inf, const float* A, const float* C,
                    int npoles) {
    if (!out || !yee_ctx || npoles < 1 || npoles > MAXP || eps_inf <= 0.f)
        return -1;
    DebyeCtx* d = (DebyeCtx*)std::calloc(1, sizeof(DebyeCtx));
    float *hx, *hy, *hz;
    float dt;
    if (ff_yee3d_get_fields(yee_ctx, &d->ex, &d->ey, &d->ez, &hx, &hy, &hz)
        || ff_yee3d_get_meta(yee_ctx, &d->nx, &d->ny, &d->nz, &dt)
        || ff_yee3d_get_material_map(yee_ctx, &d->mat)) {
        std::free(d);
        return -2;
    }
    if (!d->mat || z0 < 0 || z1 > d->nz || z1 <= z0) {
        std::free(d);
        return -3;
    }
    d->z0 = z0; d->z1 = z1;
    d->plane = (long long)d->nx * d->ny;
    d->slab = d->plane * (z1 - z0);
    d->mat_id = mat_id;
    d->np = npoles;
    d->inv_einf = 1.0f / eps_inf;
    FF_CHECK(cudaMalloc(&d->dA, npoles * sizeof(float)));
    FF_CHECK(cudaMalloc(&d->dC, npoles * sizeof(float)));
    FF_CHECK(cudaMemcpy(d->dA, A, npoles * sizeof(float),
                        cudaMemcpyHostToDevice));
    FF_CHECK(cudaMemcpy(d->dC, C, npoles * sizeof(float),
                        cudaMemcpyHostToDevice));
    size_t pbytes = (size_t)npoles * 3 * d->slab * sizeof(float);
    size_t sbytes = (size_t)3 * d->slab * sizeof(float);
    if (cudaMalloc(&d->P, pbytes) != cudaSuccess ||
        cudaMalloc(&d->snap, sbytes) != cudaSuccess) {
        if (d->P) cudaFree(d->P);
        cudaFree(d->dA);
        cudaFree(d->dC);
        std::free(d);
        return -4;
    }
    cudaMemset(d->P, 0, pbytes);
    *out = d;
    return 0;
}

int ff_debye_pre(void* dctx) {
    DebyeCtx* d = (DebyeCtx*)dctx;
    int grid;
    int block = launch_dims(d->slab, &grid);
    snap_e<<<grid, block>>>(*d);
    return (int)cudaGetLastError();
}

int ff_debye_post(void* dctx) {
    DebyeCtx* d = (DebyeCtx*)dctx;
    int grid;
    int block = launch_dims(d->slab, &grid);
    correct_e<<<grid, block>>>(*d);
    return (int)cudaGetLastError();
}

// Convenience test driver: full run with a probe trace, hooks applied
// around each public-ABI Yee step (same composition a ports+Debye
// production driver uses).
int ff_debye_run_probe(void* dctx, void* yee_ctx, int nsteps, int src_comp,
                       int si, int sj, int sk, const float* src_wave,
                       int probe_comp, int pi, int pj, int pk,
                       float* probe_out) {
    DebyeCtx* d = (DebyeCtx*)dctx;
    float* f[6];
    if (ff_yee3d_get_fields(yee_ctx, &f[0], &f[1], &f[2], &f[3], &f[4],
                            &f[5]))
        return -1;
    long long pidx = (long long)pi + (long long)d->nx *
                     ((long long)pj + (long long)d->ny * pk);
    for (int t = 0; t < nsteps; ++t) {
        int rc = ff_debye_pre(dctx);
        if (rc) return rc;
        rc = ff_yee3d_step(yee_ctx, 1, src_comp, si, sj, sk,
                           src_wave ? src_wave + t : nullptr);
        if (rc) return rc;
        rc = ff_debye_post(dctx);
        if (rc) return rc;
        FF_CHECK(cudaMemcpy(probe_out + t, f[probe_comp] + pidx,
                            sizeof(float), cudaMemcpyDeviceToHost));
    }
    FF_CHECK(cudaDeviceSynchronize());
    return 0;
}

void ff_debye_destroy(void* dctx) {
    DebyeCtx* d = (DebyeCtx*)dctx;
    if (!d) return;
    if (d->P) cudaFree(d->P);
    if (d->snap) cudaFree(d->snap);
    if (d->dA) cudaFree(d->dA);
    if (d->dC) cudaFree(d->dC);
    std::free(d);
}

}  // extern "C"
