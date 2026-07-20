// SPDX-License-Identifier: Apache-2.0
// ffdtd lumped ports + on-the-fly DFT (P1.2, ff-p12-ports lane).
//
// Port model (openEMS Feed_R pattern): the port RESISTOR lives in the
// material array (caller assigns a per-port material with kappa_norm
// matching R distributed over the gap column - pyff/ffdtd_solver.py does
// this); this module only injects the soft E source and records V(t), I(t)
// with on-the-fly DFT:
//   V(t) = sum over the gap column of Ez * dz_local   (line integral)
//   I(t) = Ez(mid cell) * sigma_mid * dA_local        (resistor current)
// a/b waves and S-parameters follow on the host from V_f, I_f:
//   a = (V + I R)/(2 sqrt R),  b = (V - I R)/(2 sqrt R)
// which needs no source normalization at all.
//
// Ports are vertical (z) columns - matching pyff's board ports, which are
// always trace-sheet -> reference-sheet columns.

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
int ff_yee3d_step(ff3d_ctx*, int, int, int, int, int, const float*);
}

namespace {

struct Port {
    int i, j, k_lo, k_hi;      // Ez edges k_lo..k_hi-1 form the gap column
    float r_norm;              // port resistance in eta0 units
    float sigma_dA_mid;        // I = Ez[mid] * sigma_mid * dA  (host-computed)
    float inv_cells;           // 1 / gap cell count
    int excite;
    // per-cell dz (normalized) for the V line integral, device pointer
    float* dz_cells;           // length k_hi - k_lo
};

struct FfPorts {
    ff3d_ctx* g;
    int nx, ny, nz;
    float dt;
    float* ez;                 // device field pointer (borrowed)
    int n_ports;
    Port ports[16];
    // DFT state
    int n_freq;
    float* omega;              // device, length n_freq (rad per step)
    float* acc_re;             // device [port][freq]
    float* acc_im;
    // per-step scratch: V and I per port (device)
    float* vi;                 // [port*2] : V, I
    long long step_count;
    int src_port;
};

// gather V (line integral) and I (mid-cell) for every port - tiny kernel
__global__ void gather_vi(FfPorts p) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= p.n_ports) return;
    const Port& pt = p.ports[q];
    long long base = (long long)pt.i + (long long)p.nx *
                     ((long long)pt.j + (long long)p.ny * 0);
    float v = 0.f;
    for (int k = pt.k_lo; k < pt.k_hi; ++k) {
        long long c = base + (long long)p.nx * p.ny * k;
        v += p.ez[c] * pt.dz_cells[k - pt.k_lo];
    }
    int km = (pt.k_lo + pt.k_hi) / 2;
    long long cm = base + (long long)p.nx * p.ny * km;
    float cur = p.ez[cm] * pt.sigma_dA_mid;
    p.vi[q * 2 + 0] = v;
    p.vi[q * 2 + 1] = cur;
}

// accumulate the DFT of V and I: acc[port][freq] += x * exp(-j w t)
__global__ void dft_accum(FfPorts p) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int total = p.n_ports * p.n_freq * 2;   // x2: V and I streams
    if (t >= total) return;
    int stream = t % 2;                     // 0 = V, 1 = I
    int f = (t / 2) % p.n_freq;
    int q = t / (2 * p.n_freq);
    float x = p.vi[q * 2 + stream];
    float ph = p.omega[f] * (float)p.step_count;
    float c, s;
    __sincosf(ph, &s, &c);
    int idx = (q * p.n_freq + f) * 2 + stream;
    p.acc_re[idx] += x * c;
    p.acc_im[idx] -= x * s;
}

// soft source: add to every Ez edge of the excited port's column
__global__ void inject(FfPorts p, float value) {
    if (p.src_port < 0) return;
    const Port& pt = p.ports[p.src_port];
    int k = pt.k_lo + blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pt.k_hi) return;
    long long c = (long long)pt.i + (long long)p.nx *
                  ((long long)pt.j + (long long)p.ny * k);
    p.ez[c] += value * pt.inv_cells;
}

}  // namespace

extern "C" {

int ff_ports_create(FfPorts** out, ff3d_ctx* g, int n_freq,
                    const float* freq_per_step) {
    if (!out || !g || n_freq < 1 || n_freq > 4096) return -1;
    FfPorts* p = (FfPorts*)std::calloc(1, sizeof(FfPorts));
    p->g = g;
    float *ex, *ey, *hx, *hy, *hz;
    if (ff_yee3d_get_fields(g, &ex, &ey, &p->ez, &hx, &hy, &hz)) return -2;
    if (ff_yee3d_get_meta(g, &p->nx, &p->ny, &p->nz, &p->dt)) return -2;
    p->n_freq = n_freq;
    p->src_port = -1;
    float* om = (float*)std::malloc(n_freq * sizeof(float));
    for (int f = 0; f < n_freq; ++f)
        om[f] = 2.0f * (float)M_PI * freq_per_step[f];  // rad per step
    FF_CHECK(cudaMalloc(&p->omega, n_freq * sizeof(float)));
    FF_CHECK(cudaMemcpy(p->omega, om, n_freq * sizeof(float),
                        cudaMemcpyHostToDevice));
    std::free(om);
    *out = p;
    return 0;
}

// dz_cells: host array of local dz (normalized units), length k_hi-k_lo.
// sigma_dA_mid: sigma*dA of the middle gap cell (host-computed from the
// distributed port resistance and local spacings).
int ff_ports_add(FfPorts* p, int i, int j, int k_lo, int k_hi, float r_norm,
                 const float* dz_cells, float sigma_dA_mid, int excite) {
    if (!p || p->n_ports >= 16 || k_hi <= k_lo) return -1;
    Port& pt = p->ports[p->n_ports];
    pt.i = i; pt.j = j; pt.k_lo = k_lo; pt.k_hi = k_hi;
    pt.r_norm = r_norm;
    pt.sigma_dA_mid = sigma_dA_mid;
    pt.inv_cells = 1.0f / (k_hi - k_lo);
    pt.excite = excite;
    int n = k_hi - k_lo;
    FF_CHECK(cudaMalloc(&pt.dz_cells, n * sizeof(float)));
    FF_CHECK(cudaMemcpy(pt.dz_cells, dz_cells, n * sizeof(float),
                        cudaMemcpyHostToDevice));
    if (excite) p->src_port = p->n_ports;
    p->n_ports++;
    return 0;
}

int ff_ports_alloc_acc(FfPorts* p) {
    size_t bytes = (size_t)p->n_ports * p->n_freq * 2 * sizeof(float);
    FF_CHECK(cudaMalloc(&p->acc_re, bytes));
    FF_CHECK(cudaMalloc(&p->acc_im, bytes));
    FF_CHECK(cudaMemset(p->acc_re, 0, bytes));
    FF_CHECK(cudaMemset(p->acc_im, 0, bytes));
    FF_CHECK(cudaMalloc(&p->vi, p->n_ports * 2 * sizeof(float)));
    p->step_count = 0;
    return 0;
}

// run nsteps: field update (via the main module), source injection, V/I
// gather, DFT accumulation - all on-device per step.
int ff_ports_run(FfPorts* p, int nsteps, const float* src_wave) {
    int vi_grid = (p->n_ports + 31) / 32;
    int dft_total = p->n_ports * p->n_freq * 2;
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

// fetch accumulated spectra: arrays sized [n_ports * n_freq]
int ff_ports_get(FfPorts* p, float* v_re, float* v_im, float* i_re,
                 float* i_im) {
    int n = p->n_ports * p->n_freq;
    float* h_re = (float*)std::malloc(n * 2 * sizeof(float));
    float* h_im = (float*)std::malloc(n * 2 * sizeof(float));
    FF_CHECK(cudaMemcpy(h_re, p->acc_re, n * 2 * sizeof(float),
                        cudaMemcpyDeviceToHost));
    FF_CHECK(cudaMemcpy(h_im, p->acc_im, n * 2 * sizeof(float),
                        cudaMemcpyDeviceToHost));
    for (int q = 0; q < p->n_ports; ++q)
        for (int f = 0; f < p->n_freq; ++f) {
            int src = (q * p->n_freq + f) * 2;
            v_re[q * p->n_freq + f] = h_re[src + 0];
            v_im[q * p->n_freq + f] = h_im[src + 0];
            i_re[q * p->n_freq + f] = h_re[src + 1];
            i_im[q * p->n_freq + f] = h_im[src + 1];
        }
    std::free(h_re);
    std::free(h_im);
    return 0;
}

void ff_ports_destroy(FfPorts* p) {
    if (!p) return;
    for (int q = 0; q < p->n_ports; ++q)
        if (p->ports[q].dz_cells) cudaFree(p->ports[q].dz_cells);
    float* ptrs[] = {p->omega, p->acc_re, p->acc_im, p->vi};
    for (float* x : ptrs)
        if (x) cudaFree(x);
    std::free(p);
}

}  // extern "C"
