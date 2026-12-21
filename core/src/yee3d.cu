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

// One CPML face: psi recursion state over a slab of `d` nodes starting at
// absolute axis index i0. Four psi arrays per face (two E-side curl terms,
// two H-side), each sized d * (cross-section), layout matching the slab
// kernels below. Null when the face is not absorbing.
struct CpmlSlab {
    int i0, d;
    float *pe1, *pe2, *ph1, *ph2;
};

struct Grid3D {
    int nx, ny, nz;
    long long n;
    float dt;
    float *ex, *ey, *ez, *hx, *hy, *hz;   // device SoA fields
    // graded inverse-spacing tables premultiplied by dt (device; null =
    // uniform dt/1). e_*: dual spacings for E updates; h_*: primal for H.
    float *e_x, *e_y, *e_z, *h_x, *h_y, *h_z;
    unsigned char* mat;                   // per-cell material index (null = vacuum)
    float *ca_tab, *cb_tab;               // E-update coefficient tables: Ex
    // the same for Ey and for Ez. They differ only for the cells of a
    // copper SHEET, which pin some components and leave the others to
    // the dielectric (see ff_yee3d_set_materials)
    float *cay_tab, *cby_tab, *caz_tab, *cbz_tab;
    int px, py, pz;                       // periodic flags
    // CPML (Roden&Gedney, kappa folded into e_/h_ tables by the driver):
    // per-axis b/c coefficient tables (full axis length, zero outside PML;
    // c includes dt / local spacing) + per-face psi slabs.
    float *be_x, *ce_x, *bh_x, *ch_x;
    float *be_y, *ce_y, *bh_y, *ch_y;
    float *be_z, *ce_z, *bh_z, *ch_z;
    CpmlSlab cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi;
    int has_cpml;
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

        float ca = 1.f, cb = 1.f, cay = 1.f, cby = 1.f, caz = 1.f, cbz = 1.f;
        if (g.mat) {
            unsigned char m = g.mat[c];
            ca = g.ca_tab[m];
            cb = g.cb_tab[m];
            cay = g.cay_tab[m];
            cby = g.cby_tab[m];
            caz = g.caz_tab[m];
            cbz = g.cbz_tab[m];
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
            g.ey[c] = cay * g.ey[c] + cby * v;
        }
        // Ez: tangential to x/y walls
        if (ok_im && ok_jm && !top_x && !top_y && !(k == g.nz - 1 && !g.pz)) {
            float v = (hy0 - g.hy[idx3(im, j, k, g.nx, g.ny)]) * cx
                    - (hx0 - g.hx[idx3(i, jm, k, g.nx, g.ny)]) * cy;
            g.ez[c] = caz * g.ez[c] + cbz * v;
        }
    }
}

__global__ void add_source_3d(float* field, long long idx, float v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) field[idx] += v;
}

// ---- CPML slab correction kernels ------------------------------------
// Run after the matching main update; they recompute the one axis
// derivative, advance the psi recursion, and add the stretched-coordinate
// correction. Signs mirror the curl terms in update_h/update_e exactly.
// Guards replicate the main-kernel update ranges so walls stay PEC.

__global__ void cpml_x_h(Grid3D g, CpmlSlab s) {
    long long tot = (long long)s.d * g.ny * g.nz;
    long long t0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long t = t0; t < tot; t += stride) {
        int a = (int)(t % s.d);
        int j = (int)((t / s.d) % g.ny);
        int k = (int)(t / ((long long)s.d * g.ny));
        int i = s.i0 + a;
        long long c = idx3(i, j, k, g.nx, g.ny);
        int ip = i + 1;
        bool ok_ip = ip < g.nx || g.px;
        if (ip >= g.nx) ip = 0;
        bool ok_jp = j + 1 < g.ny || g.py;
        bool ok_kp = k + 1 < g.nz || g.pz;
        float bh = g.bh_x[i], ch = g.ch_x[i];
        if (ok_ip && ok_kp) {  // Hy: +dEz/dx
            float p = bh * s.ph1[t] + ch * (g.ez[idx3(ip, j, k, g.nx, g.ny)] - g.ez[c]);
            s.ph1[t] = p;
            g.hy[c] += p;
        }
        if (ok_ip && ok_jp) {  // Hz: -dEy/dx
            float p = bh * s.ph2[t] + ch * (g.ey[idx3(ip, j, k, g.nx, g.ny)] - g.ey[c]);
            s.ph2[t] = p;
            g.hz[c] -= p;
        }
    }
}

__global__ void cpml_x_e(Grid3D g, CpmlSlab s) {
    long long tot = (long long)s.d * g.ny * g.nz;
    long long t0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long t = t0; t < tot; t += stride) {
        int a = (int)(t % s.d);
        int j = (int)((t / s.d) % g.ny);
        int k = (int)(t / ((long long)s.d * g.ny));
        int i = s.i0 + a;
        long long c = idx3(i, j, k, g.nx, g.ny);
        int im = i - 1;
        bool ok_im = im >= 0 || g.px;
        if (im < 0) im = g.nx - 1;
        bool ok_km = (k - 1 >= 0) || g.pz;
        bool ok_jm = (j - 1 >= 0) || g.py;
        bool top_x = (i == g.nx - 1) && !g.px;
        bool top_y = (j == g.ny - 1) && !g.py;
        bool top_z = (k == g.nz - 1) && !g.pz;
        float be = g.be_x[i], ce = g.ce_x[i];
        float cby = 1.f, cbz = 1.f;
        if (g.mat) { cby = g.cby_tab[g.mat[c]]; cbz = g.cbz_tab[g.mat[c]]; }
        if (ok_im && ok_km && !top_x && !top_z && !(j == g.ny - 1 && !g.py)) {
            // Ey: -dHz/dx
            float p = be * s.pe1[t] + ce * (g.hz[c] - g.hz[idx3(im, j, k, g.nx, g.ny)]);
            s.pe1[t] = p;
            g.ey[c] -= cby * p;
        }
        if (ok_im && ok_jm && !top_x && !top_y && !(k == g.nz - 1 && !g.pz)) {
            // Ez: +dHy/dx
            float p = be * s.pe2[t] + ce * (g.hy[c] - g.hy[idx3(im, j, k, g.nx, g.ny)]);
            s.pe2[t] = p;
            g.ez[c] += cbz * p;
        }
    }
}

__global__ void cpml_y_h(Grid3D g, CpmlSlab s) {
    long long tot = (long long)g.nx * s.d * g.nz;
    long long t0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long t = t0; t < tot; t += stride) {
        int i = (int)(t % g.nx);
        int a = (int)((t / g.nx) % s.d);
        int k = (int)(t / ((long long)g.nx * s.d));
        int j = s.i0 + a;
        long long c = idx3(i, j, k, g.nx, g.ny);
        int jp = j + 1;
        bool ok_jp = jp < g.ny || g.py;
        if (jp >= g.ny) jp = 0;
        bool ok_ip = i + 1 < g.nx || g.px;
        bool ok_kp = k + 1 < g.nz || g.pz;
        float bh = g.bh_y[j], ch = g.ch_y[j];
        if (ok_jp && ok_kp) {  // Hx: -dEz/dy
            float p = bh * s.ph1[t] + ch * (g.ez[idx3(i, jp, k, g.nx, g.ny)] - g.ez[c]);
            s.ph1[t] = p;
            g.hx[c] -= p;
        }
        if (ok_ip && ok_jp) {  // Hz: +dEx/dy
            float p = bh * s.ph2[t] + ch * (g.ex[idx3(i, jp, k, g.nx, g.ny)] - g.ex[c]);
            s.ph2[t] = p;
            g.hz[c] += p;
        }
    }
}

__global__ void cpml_y_e(Grid3D g, CpmlSlab s) {
    long long tot = (long long)g.nx * s.d * g.nz;
    long long t0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long t = t0; t < tot; t += stride) {
        int i = (int)(t % g.nx);
        int a = (int)((t / g.nx) % s.d);
        int k = (int)(t / ((long long)g.nx * s.d));
        int j = s.i0 + a;
        long long c = idx3(i, j, k, g.nx, g.ny);
        int jm = j - 1;
        bool ok_jm = jm >= 0 || g.py;
        if (jm < 0) jm = g.ny - 1;
        bool ok_im = (i - 1 >= 0) || g.px;
        bool ok_km = (k - 1 >= 0) || g.pz;
        bool top_x = (i == g.nx - 1) && !g.px;
        bool top_y = (j == g.ny - 1) && !g.py;
        bool top_z = (k == g.nz - 1) && !g.pz;
        float be = g.be_y[j], ce = g.ce_y[j];
        float cb = 1.f, cbz = 1.f;
        if (g.mat) { cb = g.cb_tab[g.mat[c]]; cbz = g.cbz_tab[g.mat[c]]; }
        if (ok_jm && ok_km && !top_y && !top_z && !(i == g.nx - 1 && !g.px)) {
            // Ex: +dHz/dy
            float p = be * s.pe1[t] + ce * (g.hz[c] - g.hz[idx3(i, jm, k, g.nx, g.ny)]);
            s.pe1[t] = p;
            g.ex[c] += cb * p;
        }
        if (ok_im && ok_jm && !top_x && !top_y && !(k == g.nz - 1 && !g.pz)) {
            // Ez: -dHx/dy
            float p = be * s.pe2[t] + ce * (g.hx[c] - g.hx[idx3(i, jm, k, g.nx, g.ny)]);
            s.pe2[t] = p;
            g.ez[c] -= cbz * p;
        }
    }
}

__global__ void cpml_z_h(Grid3D g, CpmlSlab s) {
    long long tot = (long long)g.nx * g.ny * s.d;
    long long t0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long t = t0; t < tot; t += stride) {
        int i = (int)(t % g.nx);
        int j = (int)((t / g.nx) % g.ny);
        int a = (int)(t / ((long long)g.nx * g.ny));
        int k = s.i0 + a;
        long long c = idx3(i, j, k, g.nx, g.ny);
        int kp = k + 1;
        bool ok_kp = kp < g.nz || g.pz;
        if (kp >= g.nz) kp = 0;
        bool ok_ip = i + 1 < g.nx || g.px;
        bool ok_jp = j + 1 < g.ny || g.py;
        float bh = g.bh_z[k], ch = g.ch_z[k];
        if (ok_jp && ok_kp) {  // Hx: +dEy/dz
            float p = bh * s.ph1[t] + ch * (g.ey[idx3(i, j, kp, g.nx, g.ny)] - g.ey[c]);
            s.ph1[t] = p;
            g.hx[c] += p;
        }
        if (ok_ip && ok_kp) {  // Hy: -dEx/dz
            float p = bh * s.ph2[t] + ch * (g.ex[idx3(i, j, kp, g.nx, g.ny)] - g.ex[c]);
            s.ph2[t] = p;
            g.hy[c] -= p;
        }
    }
}

__global__ void cpml_z_e(Grid3D g, CpmlSlab s) {
    long long tot = (long long)g.nx * g.ny * s.d;
    long long t0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long t = t0; t < tot; t += stride) {
        int i = (int)(t % g.nx);
        int j = (int)((t / g.nx) % g.ny);
        int a = (int)(t / ((long long)g.nx * g.ny));
        int k = s.i0 + a;
        long long c = idx3(i, j, k, g.nx, g.ny);
        int km = k - 1;
        bool ok_km = km >= 0 || g.pz;
        if (km < 0) km = g.nz - 1;
        bool ok_im = (i - 1 >= 0) || g.px;
        bool ok_jm = (j - 1 >= 0) || g.py;
        bool top_x = (i == g.nx - 1) && !g.px;
        bool top_y = (j == g.ny - 1) && !g.py;
        bool top_z = (k == g.nz - 1) && !g.pz;
        float be = g.be_z[k], ce = g.ce_z[k];
        float cb = 1.f, cby = 1.f;
        if (g.mat) { cb = g.cb_tab[g.mat[c]]; cby = g.cby_tab[g.mat[c]]; }
        if (ok_jm && ok_km && !top_y && !top_z && !(i == g.nx - 1 && !g.px)) {
            // Ex: -dHy/dz
            float p = be * s.pe1[t] + ce * (g.hy[c] - g.hy[idx3(i, j, km, g.nx, g.ny)]);
            s.pe1[t] = p;
            g.ex[c] -= cb * p;
        }
        if (ok_im && ok_km && !top_x && !top_z && !(j == g.ny - 1 && !g.py)) {
            // Ey: +dHx/dz
            float p = be * s.pe2[t] + ce * (g.hx[c] - g.hx[idx3(i, j, km, g.nx, g.ny)]);
            s.pe2[t] = p;
            g.ey[c] += cby * p;
        }
    }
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
    if (g->mat == nullptr) FF_CHECK(cudaMalloc(&g->mat, (size_t)g->n));
    FF_CHECK(cudaMemcpy(g->mat, mat, (size_t)g->n, cudaMemcpyHostToDevice));
    // eps_r[m] >= 0: a dielectric. -2 < eps_r[m] < 0 (-1 by convention):
    // PEC, all three components of the cell pinned. eps_r[m] <= -2: a
    // cell of a copper SHEET on its lower node plane. With
    // v = -eps_r[m] - 1 = 1000 * kind + e: Ex and Ey pinned (kind 0), Ex
    // alone (1) or Ey alone (2); every other component, Ez always, is
    // free in a medium of eps e and kappa_norm[m].
    //
    // A cell owns the three edges that leave its lower node. Pinning all
    // three for sheet copper gave the sheet (a) a cell of thickness to
    // the electric field and none to the magnetic field, and (b) no pin
    // on the far two of each cell's four in-plane edges, so its last
    // row of nodes was conductor across the strip and not along it. C up,
    // L not: a 0.11 mm stripline 0.19 mm from its planes read 56.4 ohm
    // for 63.8 and eps_eff 5.1 for 4.5. The rasterizer now hands every
    // edge of a copper cell to the cell that owns it.
    float ca[3][256] = {{0}}, cb[3][256] = {{0}};
    for (int m = 0; m < n_mats; ++m) {
        float k = kappa_norm ? kappa_norm[m] : 0.f;
        float e = eps_r[m];
        bool pin[3] = {false, false, false};
        if (e < 0.f && e > -2.f) {
            pin[0] = pin[1] = pin[2] = true;
        } else if (e <= -2.f) {
            float v = -e - 1.f;
            int kind = (int)(v / 1000.f);
            e = v - 1000.f * (float)kind;
            pin[0] = kind != 2;
            pin[1] = kind != 1;
        }
        for (int a = 0; a < 3; ++a) {
            if (pin[a]) continue;
            ca[a][m] = (1.f - k) / (1.f + k);
            cb[a][m] = 1.f / (e * (1.f + k));
        }
    }
    struct { float** dst; const float* src; } tabs[6] = {
        {&g->ca_tab, ca[0]}, {&g->cb_tab, cb[0]},
        {&g->cay_tab, ca[1]}, {&g->cby_tab, cb[1]},
        {&g->caz_tab, ca[2]}, {&g->cbz_tab, cb[2]}};
    for (auto& t : tabs) {
        if (*t.dst == nullptr)
            FF_CHECK(cudaMalloc(t.dst, 256 * sizeof(float)));
        FF_CHECK(cudaMemcpy(*t.dst, t.src, 256 * sizeof(float),
                            cudaMemcpyHostToDevice));
    }
    return 0;
}

// Allocate + zero one CPML face's psi state. cross = product of the two
// non-slab axis lengths.
static int alloc_slab(CpmlSlab* s, int i0, int d, long long cross) {
    s->i0 = i0;
    s->d = d;
    if (d <= 0) { s->pe1 = s->pe2 = s->ph1 = s->ph2 = nullptr; return 0; }
    size_t bytes = (size_t)d * cross * sizeof(float);
    float** ps[4] = {&s->pe1, &s->pe2, &s->ph1, &s->ph2};
    for (auto p : ps) {
        FF_CHECK(cudaMalloc(p, bytes));
        FF_CHECK(cudaMemset(*p, 0, bytes));
    }
    return 0;
}

int ff_yee3d_set_cpml(ff3d_ctx* g, int dx_lo, int dx_hi, int dy_lo, int dy_hi,
                      int dz_lo, int dz_hi,
                      const float* be_x, const float* ce_x,
                      const float* bh_x, const float* ch_x,
                      const float* be_y, const float* ce_y,
                      const float* bh_y, const float* ch_y,
                      const float* be_z, const float* ce_z,
                      const float* bh_z, const float* ch_z) {
    if (!g) return -1;
    if (dx_lo + dx_hi >= g->nx || dy_lo + dy_hi >= g->ny ||
        dz_lo + dz_hi >= g->nz)
        return -2;
    if ((dx_lo || dx_hi) && g->px) return -3;  // periodic axis can't absorb
    if ((dy_lo || dy_hi) && g->py) return -3;
    if ((dz_lo || dz_hi) && g->pz) return -3;
    struct { float** dst; const float* src; int n; } tabs[12] = {
        {&g->be_x, be_x, g->nx}, {&g->ce_x, ce_x, g->nx},
        {&g->bh_x, bh_x, g->nx}, {&g->ch_x, ch_x, g->nx},
        {&g->be_y, be_y, g->ny}, {&g->ce_y, ce_y, g->ny},
        {&g->bh_y, bh_y, g->ny}, {&g->ch_y, ch_y, g->ny},
        {&g->be_z, be_z, g->nz}, {&g->ce_z, ce_z, g->nz},
        {&g->bh_z, bh_z, g->nz}, {&g->ch_z, ch_z, g->nz}};
    for (auto& t : tabs) {
        if (!t.src) return -4;
        if (*t.dst == nullptr)
            FF_CHECK(cudaMalloc(t.dst, t.n * sizeof(float)));
        FF_CHECK(cudaMemcpy(*t.dst, t.src, t.n * sizeof(float),
                            cudaMemcpyHostToDevice));
    }
    long long cx = (long long)g->ny * g->nz;
    long long cy = (long long)g->nx * g->nz;
    long long cz = (long long)g->nx * g->ny;
    int rc = 0;
    if ((rc = alloc_slab(&g->cx_lo, 0, dx_lo, cx))) return rc;
    if ((rc = alloc_slab(&g->cx_hi, g->nx - dx_hi, dx_hi, cx))) return rc;
    if ((rc = alloc_slab(&g->cy_lo, 0, dy_lo, cy))) return rc;
    if ((rc = alloc_slab(&g->cy_hi, g->ny - dy_hi, dy_hi, cy))) return rc;
    if ((rc = alloc_slab(&g->cz_lo, 0, dz_lo, cz))) return rc;
    if ((rc = alloc_slab(&g->cz_hi, g->nz - dz_hi, dz_hi, cz))) return rc;
    g->has_cpml = 1;
    return 0;
}

static inline int slab_grid(const CpmlSlab& s, long long cross, int block) {
    long long want = ((long long)s.d * cross + block - 1) / block;
    return want > 65535 ? 65535 : (int)want;
}

// ---- split-phase stepping (P1.3 multi-GPU, additive ABI) -----------
// Same physics as ff_yee3d_step but the H and E halves are separately
// callable so a domain-decomposed driver can exchange halo planes
// between them. ASYNC by design (no device sync) so two GPUs overlap;
// call ff_yee3d_sync before reading fields.

int ff_yee3d_step_h(ff3d_ctx* g) {
    const int block = 256;
    long long want = (g->n + block - 1) / block;
    int grid = want > 1048576 ? 1048576 : (int)want;
    long long cx = (long long)g->ny * g->nz;
    long long cy = (long long)g->nx * g->nz;
    long long cz = (long long)g->nx * g->ny;
    update_h<<<grid, block>>>(*g);
    if (g->has_cpml) {
        if (g->cx_lo.d) cpml_x_h<<<slab_grid(g->cx_lo, cx, block), block>>>(*g, g->cx_lo);
        if (g->cx_hi.d) cpml_x_h<<<slab_grid(g->cx_hi, cx, block), block>>>(*g, g->cx_hi);
        if (g->cy_lo.d) cpml_y_h<<<slab_grid(g->cy_lo, cy, block), block>>>(*g, g->cy_lo);
        if (g->cy_hi.d) cpml_y_h<<<slab_grid(g->cy_hi, cy, block), block>>>(*g, g->cy_hi);
        if (g->cz_lo.d) cpml_z_h<<<slab_grid(g->cz_lo, cz, block), block>>>(*g, g->cz_lo);
        if (g->cz_hi.d) cpml_z_h<<<slab_grid(g->cz_hi, cz, block), block>>>(*g, g->cz_hi);
    }
    return (int)cudaGetLastError();
}

int ff_yee3d_step_e(ff3d_ctx* g, int src_comp, int src_i, int src_j,
                    int src_k, float src_val) {
    const int block = 256;
    long long want = (g->n + block - 1) / block;
    int grid = want > 1048576 ? 1048576 : (int)want;
    long long cx = (long long)g->ny * g->nz;
    long long cy = (long long)g->nx * g->nz;
    long long cz = (long long)g->nx * g->ny;
    update_e<<<grid, block>>>(*g);
    if (g->has_cpml) {
        if (g->cx_lo.d) cpml_x_e<<<slab_grid(g->cx_lo, cx, block), block>>>(*g, g->cx_lo);
        if (g->cx_hi.d) cpml_x_e<<<slab_grid(g->cx_hi, cx, block), block>>>(*g, g->cx_hi);
        if (g->cy_lo.d) cpml_y_e<<<slab_grid(g->cy_lo, cy, block), block>>>(*g, g->cy_lo);
        if (g->cy_hi.d) cpml_y_e<<<slab_grid(g->cy_hi, cy, block), block>>>(*g, g->cy_hi);
        if (g->cz_lo.d) cpml_z_e<<<slab_grid(g->cz_lo, cz, block), block>>>(*g, g->cz_lo);
        if (g->cz_hi.d) cpml_z_e<<<slab_grid(g->cz_hi, cz, block), block>>>(*g, g->cz_hi);
    }
    if (src_comp >= 0 && src_i >= 0) {
        float* comps[6] = {g->ex, g->ey, g->ez, g->hx, g->hy, g->hz};
        long long sidx = (long long)src_i + (long long)g->nx *
                         ((long long)src_j + (long long)g->ny * src_k);
        add_source_3d<<<1, 1>>>(comps[src_comp], sidx, src_val);
    }
    return (int)cudaGetLastError();
}

int ff_yee3d_sync(ff3d_ctx* g) {
    (void)g;
    FF_CHECK(cudaDeviceSynchronize());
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
    long long cx = (long long)g->ny * g->nz;
    long long cy = (long long)g->nx * g->nz;
    long long cz = (long long)g->nx * g->ny;
    for (int t = 0; t < nsteps; ++t) {
        update_h<<<grid, block>>>(*g);
        if (g->has_cpml) {
            if (g->cx_lo.d) cpml_x_h<<<slab_grid(g->cx_lo, cx, block), block>>>(*g, g->cx_lo);
            if (g->cx_hi.d) cpml_x_h<<<slab_grid(g->cx_hi, cx, block), block>>>(*g, g->cx_hi);
            if (g->cy_lo.d) cpml_y_h<<<slab_grid(g->cy_lo, cy, block), block>>>(*g, g->cy_lo);
            if (g->cy_hi.d) cpml_y_h<<<slab_grid(g->cy_hi, cy, block), block>>>(*g, g->cy_hi);
            if (g->cz_lo.d) cpml_z_h<<<slab_grid(g->cz_lo, cz, block), block>>>(*g, g->cz_lo);
            if (g->cz_hi.d) cpml_z_h<<<slab_grid(g->cz_hi, cz, block), block>>>(*g, g->cz_hi);
        }
        update_e<<<grid, block>>>(*g);
        if (g->has_cpml) {
            if (g->cx_lo.d) cpml_x_e<<<slab_grid(g->cx_lo, cx, block), block>>>(*g, g->cx_lo);
            if (g->cx_hi.d) cpml_x_e<<<slab_grid(g->cx_hi, cx, block), block>>>(*g, g->cx_hi);
            if (g->cy_lo.d) cpml_y_e<<<slab_grid(g->cy_lo, cy, block), block>>>(*g, g->cy_lo);
            if (g->cy_hi.d) cpml_y_e<<<slab_grid(g->cy_hi, cy, block), block>>>(*g, g->cy_hi);
            if (g->cz_lo.d) cpml_z_e<<<slab_grid(g->cz_lo, cz, block), block>>>(*g, g->cz_lo);
            if (g->cz_hi.d) cpml_z_e<<<slab_grid(g->cz_hi, cz, block), block>>>(*g, g->cz_hi);
        }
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
                     g->ca_tab, g->cb_tab, g->cay_tab, g->cby_tab,
                     g->caz_tab, g->cbz_tab,
                     g->be_x, g->ce_x, g->bh_x, g->ch_x,
                     g->be_y, g->ce_y, g->bh_y, g->ch_y,
                     g->be_z, g->ce_z, g->bh_z, g->ch_z};
    for (float* p : ptrs)
        if (p) cudaFree(p);
    CpmlSlab* slabs[] = {&g->cx_lo, &g->cx_hi, &g->cy_lo,
                         &g->cy_hi, &g->cz_lo, &g->cz_hi};
    for (CpmlSlab* s : slabs) {
        float* sp[] = {s->pe1, s->pe2, s->ph1, s->ph2};
        for (float* p : sp)
            if (p) cudaFree(p);
    }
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

// ---- accessors for sibling modules (yee3d_ports.cu) -----------------------
// Additive-only ABI (multi-session coordination): expose device field
// pointers and grid metadata so the ports/DFT module can integrate without
// touching the update-kernel code paths.

int ff_yee3d_get_fields(ff3d_ctx* g, float** ex, float** ey, float** ez,
                        float** hx, float** hy, float** hz) {
    if (!g) return -1;
    *ex = g->ex; *ey = g->ey; *ez = g->ez;
    *hx = g->hx; *hy = g->hy; *hz = g->hz;
    return 0;
}

int ff_yee3d_get_meta(ff3d_ctx* g, int* nx, int* ny, int* nz, float* dt) {
    if (!g) return -1;
    *nx = g->nx; *ny = g->ny; *nz = g->nz;
    *dt = g->dt;
    return 0;
}

// Device spacing tables (dt/d premultiplied; null when uniform). e_* are
// dual spacings (E updates), h_* primal.
int ff_yee3d_get_spacing_tables(ff3d_ctx* g,
                                float** e_x, float** e_y, float** e_z,
                                float** h_x, float** h_y, float** h_z) {
    if (!g) return -1;
    *e_x = g->e_x; *e_y = g->e_y; *e_z = g->e_z;
    *h_x = g->h_x; *h_y = g->h_y; *h_z = g->h_z;
    return 0;
}

// Device material-index map (null when no materials set). Additive
// accessor for sibling modules (yee3d_debye.cu).
int ff_yee3d_get_material_map(ff3d_ctx* g, unsigned char** mat) {
    if (!g) return -1;
    *mat = g->mat;
    return 0;
}

}  // extern "C"
