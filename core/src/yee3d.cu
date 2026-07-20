// SPDX-License-Identifier: Apache-2.0
// ffdtd 3D Yee kernels (P1.1). SoA float32 fields, x-fastest layout
// (coalesced), stateful C ABI for probe-per-step gates and benchmarks.
//
// Normalized units (c = 1, eta0 = 1), uniform spacing dx = 1 (graded
// spacing arrives as per-axis coefficient tables sharing these kernels):
//   H += dt * curl(E),   E += (ca, cb) * curl(H)
//
// Geometry convention: PEC cavity walls lie ON the outer E-node planes
// (i = 0 and i = nx-1, etc.), interior size (n-1)*dx per axis. Component
// update ranges (classic Taflove):
//   Ex: i in [0,nx-2], j in [1,ny-2], k in [1,nz-2]
//   Ey: i in [1,nx-2], j in [0,ny-2], k in [1,nz-2]
//   Ez: i in [1,nx-2], j in [1,ny-2], k in [0,nz-2]
//   Hx: i in [0,nx-1], j in [0,ny-2], k in [0,nz-2]
//   Hy: i in [0,nx-2], j in [0,ny-1], k in [0,nz-2]
//   Hz: i in [0,nx-2], j in [0,ny-2], k in [0,nz-1]
// Tangential E on the walls is never touched (stays 0) = PEC.
// A periodic axis lifts that axis's restrictions and wraps neighbors.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define FF_CHECK(call)                                                     \
    do {                                                                   \
        cudaError_t err__ = (call);                                        \
        if (err__ != cudaSuccess) {                                        \
            std::fprintf(stderr, "ffdtd CUDA error %s at %s:%d\n",         \
                         cudaGetErrorString(err__), __FILE__, __LINE__);   \
            return (int)err__;                                             \
        }                                                                  \
    } while (0)

namespace {

struct Grid3D {
    int nx, ny, nz;
    long long n;
    float dt;
    float *ex, *ey, *ez, *hx, *hy, *hz;   // device SoA fields
    // graded inverse-spacing tables premultiplied by dt (device; null =
    // uniform dt/1). e_*: dual spacings for E updates; h_*: primal for H.
    float *e_x, *e_y, *e_z, *h_x, *h_y, *h_z;
    unsigned char* mat;                   // per-cell material index (null = vacuum)
    float *ca_tab, *cb_tab;               // E-update coefficient tables
    int px, py, pz;                       // periodic flags
};

__device__ __forceinline__ long long idx3(int i, int j, int k, int nx, int ny) {
    return (long long)i + (long long)nx * ((long long)j + (long long)ny * k);
}

__global__ void update_h(Grid3D g) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long c = t; c < g.n; c += stride) {
        int i = (int)(c % g.nx);
        int j = (int)((c / g.nx) % g.ny);
        int k = (int)(c / ((long long)g.nx * g.ny));

        int ip = i + 1, jp = j + 1, kp = k + 1;
        bool ok_ip = ip < g.nx || g.px, ok_jp = jp < g.ny || g.py,
             ok_kp = kp < g.nz || g.pz;
        if (ip >= g.nx) ip = 0;
        if (jp >= g.ny) jp = 0;
        if (kp >= g.nz) kp = 0;

        float cx = g.h_x ? g.h_x[i] : g.dt;
        float cy = g.h_y ? g.h_y[j] : g.dt;
        float cz = g.h_z ? g.h_z[k] : g.dt;

        float ex0 = g.ex[c], ey0 = g.ey[c], ez0 = g.ez[c];

        // Hx += dt*(dEy/dz - dEz/dy) ; valid j<=ny-2, k<=nz-2 (or periodic)
        if (ok_jp && ok_kp) {
            float v = (g.ey[idx3(i, j, kp, g.nx, g.ny)] - ey0) * cz
                    - (g.ez[idx3(i, jp, k, g.nx, g.ny)] - ez0) * cy;
            g.hx[c] += v;
        }
        // Hy += dt*(dEz/dx - dEx/dz) ; valid i<=nx-2, k<=nz-2
        if (ok_ip && ok_kp) {
            float v = (g.ez[idx3(ip, j, k, g.nx, g.ny)] - ez0) * cx
                    - (g.ex[idx3(i, j, kp, g.nx, g.ny)] - ex0) * cz;
            g.hy[c] += v;
        }
        // Hz += dt*(dEx/dy - dEy/dx) ; valid i<=nx-2, j<=ny-2
        if (ok_ip && ok_jp) {
            float v = (g.ex[idx3(i, jp, k, g.nx, g.ny)] - ex0) * cy
                    - (g.ey[idx3(ip, j, k, g.nx, g.ny)] - ey0) * cx;
            g.hz[c] += v;
        }
    }
}

__global__ void update_e(Grid3D g) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long c = t; c < g.n; c += stride) {
        int i = (int)(c % g.nx);
        int j = (int)((c / g.nx) % g.ny);
        int k = (int)(c / ((long long)g.nx * g.ny));

        int im = i - 1, jm = j - 1, km = k - 1;
        bool ok_im = im >= 0 || g.px, ok_jm = jm >= 0 || g.py,
             ok_km = km >= 0 || g.pz;
        if (im < 0) im = g.nx - 1;
        if (jm < 0) jm = g.ny - 1;
        if (km < 0) km = g.nz - 1;
        // upper-wall tangential clamps (non-periodic): E nodes on the
        // i=nx-1 / j=ny-1 / k=nz-1 planes are wall-tangential for the
        // components perpendicular axes
        bool top_x = (i == g.nx - 1) && !g.px;
        bool top_y = (j == g.ny - 1) && !g.py;
        bool top_z = (k == g.nz - 1) && !g.pz;

        float cx = g.e_x ? g.e_x[i] : g.dt;
        float cy = g.e_y ? g.e_y[j] : g.dt;
        float cz = g.e_z ? g.e_z[k] : g.dt;

        float ca = 1.f, cb = 1.f;
        if (g.mat) {
            unsigned char m = g.mat[c];
            ca = g.ca_tab[m];
            cb = g.cb_tab[m];
        }

        float hx0 = g.hx[c], hy0 = g.hy[c], hz0 = g.hz[c];

        // Ex: tangential to y/z walls -> needs interior j,k; i on [0,nx-2]
        if (ok_jm && ok_km && !top_y && !top_z && !(i == g.nx - 1 && !g.px)) {
            float v = (hz0 - g.hz[idx3(i, jm, k, g.nx, g.ny)]) * cy
                    - (hy0 - g.hy[idx3(i, j, km, g.nx, g.ny)]) * cz;
            g.ex[c] = ca * g.ex[c] + cb * v;
        }
        // Ey: tangential to x/z walls
        if (ok_im && ok_km && !top_x && !top_z && !(j == g.ny - 1 && !g.py)) {
            float v = (hx0 - g.hx[idx3(i, j, km, g.nx, g.ny)]) * cz
                    - (hz0 - g.hz[idx3(im, j, k, g.nx, g.ny)]) * cx;
            g.ey[c] = ca * g.ey[c] + cb * v;
        }
        // Ez: tangential to x/y walls
        if (ok_im && ok_jm && !top_x && !top_y && !(k == g.nz - 1 && !g.pz)) {
            float v = (hy0 - g.hy[idx3(im, j, k, g.nx, g.ny)]) * cx
                    - (hx0 - g.hx[idx3(i, jm, k, g.nx, g.ny)]) * cy;
            g.ez[c] = ca * g.ez[c] + cb * v;
        }
    }
}

__global__ void add_source_3d(float* field, long long idx, float v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) field[idx] += v;
}

}  // namespace

extern "C" {

typedef struct Grid3D ff3d_ctx;

int ff_yee3d_create(ff3d_ctx** out, int nx, int ny, int nz, float courant,
                    int periodic_x, int periodic_y, int periodic_z) {
    if (!out || nx < 3 || ny < 3 || nz < 3) return -1;
    Grid3D* g = (Grid3D*)std::calloc(1, sizeof(Grid3D));
    g->nx = nx; g->ny = ny; g->nz = nz;
    g->n = (long long)nx * ny * nz;
    g->dt = courant / sqrtf(3.0f);
    g->px = periodic_x; g->py = periodic_y; g->pz = periodic_z;
    size_t bytes = (size_t)g->n * sizeof(float);
    float** fields[6] = {&g->ex, &g->ey, &g->ez, &g->hx, &g->hy, &g->hz};
    for (int f = 0; f < 6; ++f) {
        if (cudaMalloc(fields[f], bytes) != cudaSuccess) {
            for (int q = 0; q < f; ++q) cudaFree(*fields[q]);
            std::free(g);
            return -2;
        }
        cudaMemset(*fields[f], 0, bytes);
    }
    *out = g;
    return 0;
}

// Override the timestep (normalized units). Call BEFORE set_graded: the
// graded tables bake dt/d at upload time. The driver computes the graded
// CFL bound (pyff.ffdtd_driver.grid_tables_from_lines).
int ff_yee3d_set_dt(ff3d_ctx* g, float dt) {
    if (!g || dt <= 0.f || dt > 1.f) return -1;
    g->dt = dt;
    return 0;
}

int ff_yee3d_set_graded(ff3d_ctx* g,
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

int ff_yee3d_set_materials(ff3d_ctx* g, const unsigned char* mat,
                           const float* eps_r, const float* kappa_norm,
                           int n_mats) {
    if (!mat || !eps_r || n_mats < 1 || n_mats > 256) return -1;
    FF_CHECK(cudaMalloc(&g->mat, (size_t)g->n));
    FF_CHECK(cudaMemcpy(g->mat, mat, (size_t)g->n, cudaMemcpyHostToDevice));
    float ca[256] = {0}, cb[256] = {0};
    for (int m = 0; m < n_mats; ++m) {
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

int ff_yee3d_step(ff3d_ctx* g, int nsteps, int src_comp, int src_i, int src_j,
                  int src_k, const float* src_wave) {
    const int block = 256;
    long long want = (g->n + block - 1) / block;
    int grid = want > 1048576 ? 1048576 : (int)want;
    float* sfield = nullptr;
    long long sidx = 0;
    if (src_wave && src_i >= 0) {
        float* comps[6] = {g->ex, g->ey, g->ez, g->hx, g->hy, g->hz};
        sfield = comps[src_comp];
        sidx = (long long)src_i + (long long)g->nx *
               ((long long)src_j + (long long)g->ny * src_k);
    }
    for (int t = 0; t < nsteps; ++t) {
        update_h<<<grid, block>>>(*g);
        update_e<<<grid, block>>>(*g);
        if (sfield) add_source_3d<<<1, 1>>>(sfield, sidx, src_wave[t]);
    }
    FF_CHECK(cudaGetLastError());
    FF_CHECK(cudaDeviceSynchronize());
    return 0;
}

int ff_yee3d_read(ff3d_ctx* g, int comp, float* host_out) {
    if (comp < 0 || comp > 5) return -1;
    float* comps[6] = {g->ex, g->ey, g->ez, g->hx, g->hy, g->hz};
    FF_CHECK(cudaMemcpy(host_out, comps[comp], (size_t)g->n * sizeof(float),
                        cudaMemcpyDeviceToHost));
    return 0;
}

int ff_yee3d_run_probe(ff3d_ctx* g, int nsteps, int src_comp, int si, int sj,
                       int sk, const float* src_wave, int probe_comp, int pi,
                       int pj, int pk, float* probe_out) {
    if (probe_comp < 0 || probe_comp > 5) return -1;
    float* comps[6] = {g->ex, g->ey, g->ez, g->hx, g->hy, g->hz};
    long long pidx = (long long)pi + (long long)g->nx *
                     ((long long)pj + (long long)g->ny * pk);
    for (int t = 0; t < nsteps; ++t) {
        int rc = ff_yee3d_step(g, 1, src_comp, si, sj, sk,
                               src_wave ? src_wave + t : nullptr);
        if (rc != 0) return rc;
        FF_CHECK(cudaMemcpy(probe_out + t, comps[probe_comp] + pidx,
                            sizeof(float), cudaMemcpyDeviceToHost));
    }
    return 0;
}

void ff_yee3d_destroy(ff3d_ctx* g) {
    if (!g) return;
    float* ptrs[] = {g->ex, g->ey, g->ez, g->hx, g->hy, g->hz,
                     g->e_x, g->e_y, g->e_z, g->h_x, g->h_y, g->h_z,
                     g->ca_tab, g->cb_tab};
    for (float* p : ptrs)
        if (p) cudaFree(p);
    if (g->mat) cudaFree(g->mat);
    std::free(g);
}

double ff_yee3d_bench(int nx, int ny, int nz, int nsteps) {
    ff3d_ctx* g = nullptr;
    if (ff_yee3d_create(&g, nx, ny, nz, 0.98f, 0, 0, 0) != 0) return -1.0;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    ff_yee3d_step(g, 8, -1, -1, -1, -1, nullptr);
    cudaEventRecord(a);
    ff_yee3d_step(g, nsteps, -1, -1, -1, -1, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    double mcps = (double)g->n * nsteps / (ms * 1e-3) / 1e6;
    ff_yee3d_destroy(g);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return mcps;
}

}  // extern "C"
