// SPDX-License-Identifier: Apache-2.0
// ffdtd wave-sampling ports + on-the-fly DFT (P1.2, ff-p12-ports lane).
//
// Port frame (openEMS MSL-port style): each port is a SAMPLING PLANE on a
// transmission line - V = line integral of Ez over the gap column, I = the
// LINE current from an H-loop enclosing the trace at the plane, signed
// toward the network interior. The shunt feed resistor (a per-port kappa
// material installed by pyff/ffdtd_solver.py) only provides matched-ish
// damping; it plays no role in the wave decomposition:
//     a = (V + Z_ref I) / (2 sqrt Z_ref),  b = (V - Z_ref I) / (2 sqrt Z_ref)
// (Measuring I through the shunt resistor instead gives V/R identically
// and b == 0 - the first-cut mistake this file replaces.)

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define FF_CHECK(call)                                                     \
    do {                                                                   \
        cudaError_t err__ = (call);                                        \
        if (err__ != cudaSuccess) {                                        \
            std::fprintf(stderr, "ffports CUDA error %s at %s:%d\n",       \
                         cudaGetErrorString(err__), __FILE__, __LINE__);   \
            return (int)err__;                                             \
        }                                                                  \
    } while (0)

extern "C" {
typedef struct ff3d_ctx_opaque ff3d_ctx;
int ff_yee3d_get_fields(ff3d_ctx*, float**, float**, float**, float**,
                        float**, float**);
int ff_yee3d_get_meta(ff3d_ctx*, int*, int*, int*, float*);
int ff_yee3d_get_spacing_tables(ff3d_ctx*, float**, float**, float**,
                                float**, float**, float**);
int ff_yee3d_step(ff3d_ctx*, int, int, int, int, int, const float*);
}

namespace {

struct Port {
    // measurement V column: Ez edges k_lo..k_hi-1 at (i, j)
    int i, j, k_lo, k_hi;
    // feed column (source injection site; the shunt R material lives there)
    int fi, fj;
    float* dz_cells;           // device, length k_hi-k_lo (normalized dz)
    // I loop = the EXACT discrete Ampere circulation around the rectangle
    // of longitudinal E edges perp p0..p1 x z k0..k1 at plane a_loop
    // (derived by telescoping the yee3d.cu E-update over that rectangle;
    // leg weights are the DUAL spacings the E updates divide by).
    // axis = 0: x-trace -> Ex rectangle in (y,z) at i = a_loop
    // axis = 1: y-trace -> Ey rectangle in (x,z) at j = a_loop
    int axis, a_loop, p0, p1, k0, k1;
    float* flux_w;             // device, (p1-p0+1)*(k1-k0+1): eps*dA_dual
                               // per enclosed edge, 0 on PEC edges
    float sign;                // +1/-1: current toward the network interior
    float r_norm;              // reference impedance (eta0 units)
    float inv_cells;
    int excite;
};

struct FfPorts {
    ff3d_ctx* g;
    int nx, ny, nz;
    float dt;
    float *ex, *ey, *ez, *hx, *hy, *hz;
    float *sp_ex, *sp_ey, *sp_ez;   // device dt/d tables (dual), may be null
    float *sp_hx, *sp_hy, *sp_hz;   // device dt/d tables (primal), may be null
    int n_ports;
    Port ports[16];
    int n_freq;
    float* omega;
    float* acc_re;             // [(port*n_freq+f)*2 + stream]
    float* acc_im;
    float* vi;                 // [port*3]: V, I_loop, Ex-flux (sliver)
    long long step_count;
    int src_port;
};

__device__ __forceinline__ long long idx3(int i, int j, int k, int nx, int ny) {
    return (long long)i + (long long)nx * ((long long)j + (long long)ny * k);
}

__device__ __forceinline__ float spacing(const float* tab, int i, float dt) {
    return tab ? dt / tab[i] : 1.0f;
}

// V (line integral) and line-current I (H-loop) per port
__global__ void gather_vi(FfPorts p) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= p.n_ports) return;
    const Port& pt = p.ports[q];

    float v = 0.f;
    for (int k = pt.k_lo; k < pt.k_hi; ++k)
        v += p.ez[idx3(pt.i, pt.j, k, p.nx, p.ny)] * pt.dz_cells[k - pt.k_lo];

    // Exact discrete Ampere law: summing the yee3d E-update over the edge
    // rectangle [p0..p1]x[k0..k1] telescopes interior H to the boundary:
    //   I_x(+) = sum_k dzd(k)[Hz(p1,k) - Hz(p0-1,k)]
    //          + sum_j dyd(j)[Hy(j,k0-1) - Hy(j,k1)]
    //          = sum_rect eps dEl/dt dA_dual  +  I_sheet(PEC edges)
    // so I_sheet = circulation - jw * sum(flux_w * El) exactly (in-band).
    // Leg weights are DUAL spacings (what the E updates divide by) - primal
    // weights are wrong on graded axes and were a +% Z0 systematic.
    float cur = 0.f, flux = 0.f;
    const int nzr = pt.k1 - pt.k0 + 1;
    if (pt.axis == 0) {
        for (int k = pt.k0; k <= pt.k1; ++k) {
            float dzd = spacing(p.sp_ez, k, p.dt);
            cur += (p.hz[idx3(pt.a_loop, pt.p1, k, p.nx, p.ny)]
                    - p.hz[idx3(pt.a_loop, pt.p0 - 1, k, p.nx, p.ny)]) * dzd;
        }
        for (int j = pt.p0; j <= pt.p1; ++j) {
            float dyd = spacing(p.sp_ey, j, p.dt);
            cur += (p.hy[idx3(pt.a_loop, j, pt.k0 - 1, p.nx, p.ny)]
                    - p.hy[idx3(pt.a_loop, j, pt.k1, p.nx, p.ny)]) * dyd;
            for (int k = pt.k0; k <= pt.k1; ++k)
                flux += p.ex[idx3(pt.a_loop, j, k, p.nx, p.ny)]
                        * pt.flux_w[(j - pt.p0) * nzr + (k - pt.k0)];
        }
    } else {
        for (int i = pt.p0; i <= pt.p1; ++i) {
            float dxd = spacing(p.sp_ex, i, p.dt);
            cur += (p.hx[idx3(i, pt.a_loop, pt.k1, p.nx, p.ny)]
                    - p.hx[idx3(i, pt.a_loop, pt.k0 - 1, p.nx, p.ny)]) * dxd;
            for (int k = pt.k0; k <= pt.k1; ++k)
                flux += p.ey[idx3(i, pt.a_loop, k, p.nx, p.ny)]
                        * pt.flux_w[(i - pt.p0) * nzr + (k - pt.k0)];
        }
        for (int k = pt.k0; k <= pt.k1; ++k) {
            float dzd = spacing(p.sp_ez, k, p.dt);
            cur += (p.hz[idx3(pt.p0 - 1, pt.a_loop, k, p.nx, p.ny)]
                    - p.hz[idx3(pt.p1, pt.a_loop, k, p.nx, p.ny)]) * dzd;
        }
    }
    p.vi[q * 3 + 0] = v;
    p.vi[q * 3 + 1] = pt.sign * cur;
    p.vi[q * 3 + 2] = pt.sign * flux;
}

__global__ void dft_accum(FfPorts p) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int total = p.n_ports * p.n_freq * 3;
    if (t >= total) return;
    int stream = t % 3;
    int f = (t / 3) % p.n_freq;
    int q = t / (3 * p.n_freq);
    float x = p.vi[q * 3 + stream];
    float ph = p.omega[f] * (float)p.step_count;
    float c, s;
    __sincosf(ph, &s, &c);
    int idx = (q * p.n_freq + f) * 3 + stream;
    p.acc_re[idx] += x * c;
    p.acc_im[idx] -= x * s;
}

__global__ void inject(FfPorts p, float value) {
    if (p.src_port < 0) return;
    const Port& pt = p.ports[p.src_port];
    int k = pt.k_lo + blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pt.k_hi) return;
    p.ez[idx3(pt.fi, pt.fj, k, p.nx, p.ny)] += value * pt.inv_cells;
}

}  // namespace

extern "C" {

int ff_ports_create(FfPorts** out, ff3d_ctx* g, int n_freq,
                    const float* freq_per_step) {
    if (!out || !g || n_freq < 1 || n_freq > 4096) return -1;
    FfPorts* p = (FfPorts*)std::calloc(1, sizeof(FfPorts));
    p->g = g;
    if (ff_yee3d_get_fields(g, &p->ex, &p->ey, &p->ez, &p->hx, &p->hy,
                            &p->hz)) return -2;
    if (ff_yee3d_get_meta(g, &p->nx, &p->ny, &p->nz, &p->dt)) return -2;
    if (ff_yee3d_get_spacing_tables(g, &p->sp_ex, &p->sp_ey, &p->sp_ez,
                                    &p->sp_hx, &p->sp_hy, &p->sp_hz))
        return -2;
    p->n_freq = n_freq;
    p->src_port = -1;
    float* om = (float*)std::malloc(n_freq * sizeof(float));
    for (int f = 0; f < n_freq; ++f)
        om[f] = 2.0f * (float)M_PI * freq_per_step[f];
    FF_CHECK(cudaMalloc(&p->omega, n_freq * sizeof(float)));
    FF_CHECK(cudaMemcpy(p->omega, om, n_freq * sizeof(float),
                        cudaMemcpyHostToDevice));
    std::free(om);
    *out = p;
    return 0;
}

int ff_ports_add(FfPorts* p, int i, int j, int fi, int fj, int k_lo,
                 int k_hi, float r_norm,
                 const float* dz_cells, const float* flux_w,
                 int axis, int a_loop, int p0, int p1,
                 int k0, int k1, float sign, int excite) {
    if (!p || p->n_ports >= 16 || k_hi <= k_lo || !flux_w) return -1;
    int n_perp = (axis == 0) ? p->ny : p->nx;
    // legs live at H indices p0-1, p1, k0-1, k1 (H valid on 0..n-2)
    if (p0 - 1 < 0 || p1 > n_perp - 2 || k0 - 1 < 0 || k1 > p->nz - 2)
        return -2;
    Port& pt = p->ports[p->n_ports];
    pt.i = i; pt.j = j; pt.fi = fi; pt.fj = fj;
    pt.k_lo = k_lo; pt.k_hi = k_hi;
    pt.r_norm = r_norm;
    pt.axis = axis; pt.a_loop = a_loop; pt.p0 = p0; pt.p1 = p1;
    pt.k0 = k0; pt.k1 = k1;
    pt.sign = sign;
    pt.inv_cells = 1.0f / (k_hi - k_lo);
    pt.excite = excite;
    int n = k_hi - k_lo;
    FF_CHECK(cudaMalloc(&pt.dz_cells, n * sizeof(float)));
    FF_CHECK(cudaMemcpy(pt.dz_cells, dz_cells, n * sizeof(float),
                        cudaMemcpyHostToDevice));
    int nw = (p1 - p0 + 1) * (k1 - k0 + 1);
    FF_CHECK(cudaMalloc(&pt.flux_w, nw * sizeof(float)));
    FF_CHECK(cudaMemcpy(pt.flux_w, flux_w, nw * sizeof(float),
                        cudaMemcpyHostToDevice));
    if (excite) p->src_port = p->n_ports;
    p->n_ports++;
    return 0;
}

int ff_ports_alloc_acc(FfPorts* p) {
    size_t bytes = (size_t)p->n_ports * p->n_freq * 3 * sizeof(float);
    FF_CHECK(cudaMalloc(&p->acc_re, bytes));
    FF_CHECK(cudaMalloc(&p->acc_im, bytes));
    FF_CHECK(cudaMemset(p->acc_re, 0, bytes));
    FF_CHECK(cudaMemset(p->acc_im, 0, bytes));
    FF_CHECK(cudaMalloc(&p->vi, p->n_ports * 3 * sizeof(float)));
    p->step_count = 0;
    return 0;
}

int ff_ports_run(FfPorts* p, int nsteps, const float* src_wave) {
    int vi_grid = (p->n_ports + 31) / 32;
    int dft_total = p->n_ports * p->n_freq * 3;
    int dft_grid = (dft_total + 127) / 128;
    for (int t = 0; t < nsteps; ++t) {
        int rc = ff_yee3d_step(p->g, 1, -1, -1, -1, -1, nullptr);
        if (rc != 0) return rc;
        if (p->src_port >= 0 && src_wave) {
            const Port& pt = p->ports[p->src_port];
            inject<<<(pt.k_hi - pt.k_lo + 63) / 64, 64>>>(*p, src_wave[t]);
        }
        gather_vi<<<vi_grid, 32>>>(*p);
        dft_accum<<<dft_grid, 128>>>(*p);
        p->step_count++;
    }
    FF_CHECK(cudaGetLastError());
    FF_CHECK(cudaDeviceSynchronize());
    return 0;
}

// Per-step accumulation WITHOUT stepping (dual-GPU drivers own the
// step+halo loop). Exactly the ff_ports_run body minus the step call.
// Added under the COORDINATION.md adoption protocol (requested 12:01,
// ports lane idle > 2h) - additive, no change to existing paths.
int ff_ports_step_hook(FfPorts* p, float src_val, int do_inject) {
    int vi_grid = (p->n_ports + 31) / 32;
    int dft_total = p->n_ports * p->n_freq * 3;
    int dft_grid = (dft_total + 127) / 128;
    if (do_inject && p->src_port >= 0) {
        const Port& pt = p->ports[p->src_port];
        inject<<<(pt.k_hi - pt.k_lo + 63) / 64, 64>>>(*p, src_val);
    }
    gather_vi<<<vi_grid, 32>>>(*p);
    dft_accum<<<dft_grid, 128>>>(*p);
    p->step_count++;
    return (int)cudaGetLastError();
}

int ff_ports_get(FfPorts* p, float* v_re, float* v_im, float* i_re,
                 float* i_im, float* fx_re, float* fx_im) {
    int n = p->n_ports * p->n_freq;
    float* h_re = (float*)std::malloc(n * 3 * sizeof(float));
    float* h_im = (float*)std::malloc(n * 3 * sizeof(float));
    FF_CHECK(cudaMemcpy(h_re, p->acc_re, n * 3 * sizeof(float),
                        cudaMemcpyDeviceToHost));
    FF_CHECK(cudaMemcpy(h_im, p->acc_im, n * 3 * sizeof(float),
                        cudaMemcpyDeviceToHost));
    for (int q = 0; q < p->n_ports; ++q)
        for (int f = 0; f < p->n_freq; ++f) {
            int src = (q * p->n_freq + f) * 3;
            int dst = q * p->n_freq + f;
            v_re[dst] = h_re[src + 0];
            v_im[dst] = h_im[src + 0];
            i_re[dst] = h_re[src + 1];
            i_im[dst] = h_im[src + 1];
            if (fx_re) { fx_re[dst] = h_re[src + 2]; fx_im[dst] = h_im[src + 2]; }
        }
    std::free(h_re);
    std::free(h_im);
    return 0;
}

// debug: fetch the most recent per-step V,I samples (host copy)
int ff_ports_last_vi(FfPorts* p, float* out) {
    FF_CHECK(cudaMemcpy(out, p->vi, p->n_ports * 3 * sizeof(float),
                        cudaMemcpyDeviceToHost));
    return 0;
}

void ff_ports_destroy(FfPorts* p) {
    if (!p) return;
    for (int q = 0; q < p->n_ports; ++q) {
        if (p->ports[q].dz_cells) cudaFree(p->ports[q].dz_cells);
        if (p->ports[q].flux_w) cudaFree(p->ports[q].flux_w);
    }
    float* ptrs[] = {p->omega, p->acc_re, p->acc_im, p->vi};
    for (float* x : ptrs)
        if (x) cudaFree(x);
    std::free(p);
}

}  // extern "C"
