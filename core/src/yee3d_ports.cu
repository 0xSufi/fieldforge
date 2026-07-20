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
    // I loop: enclosing the trace at plane index a_loop on the trace axis.
    // axis = 0: x-trace -> loop in (y,z) at i = a_loop, perp range p0..p1
    // axis = 1: y-trace -> loop in (x,z) at j = a_loop
    int axis, a_loop, p0, p1, k_top, k_bot;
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
    float *sp_hx, *sp_hy, *sp_hz;   // device dt/d tables (primal), may be null
    int n_ports;
    Port ports[16];
    int n_freq;
    float* omega;
    float* acc_re;             // [(port*n_freq+f)*2 + stream]
    float* acc_im;
    float* vi;                 // [port*2]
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

    // Ampere loop: top/bottom legs use the tangential in-plane H component,
    // side legs use Hz. For axis=0 the in-plane component is Hy; axis=1 Hx.
    // CCW circulation seen from the +axis direction (right-handed frame):
    //   I_x(+) = sum[Hy(k_top) - Hy(k_bot)] dy + sum[Hz(p1+1) - Hz(p0-1)] dz
    // (top leg +y at low z, right leg +z, bottom leg -y, left leg -z)
    float cur = 0.f;
    if (pt.axis == 0) {
        for (int j = pt.p0; j <= pt.p1; ++j) {
            float dy = spacing(p.sp_hy, j, p.dt);
            cur += (p.hy[idx3(pt.a_loop, j, pt.k_top, p.nx, p.ny)]
                    - p.hy[idx3(pt.a_loop, j, pt.k_bot, p.nx, p.ny)]) * dy;
        }
        for (int k = pt.k_top; k <= pt.k_bot; ++k) {
            float dz = spacing(p.sp_hz, k, p.dt);
            cur += (p.hz[idx3(pt.a_loop, pt.p1 + 1, k, p.nx, p.ny)]
                    - p.hz[idx3(pt.a_loop, pt.p0 - 1, k, p.nx, p.ny)]) * dz;
        }
    } else {
        // I_y(+): CCW seen from +y swaps the leg roles (left-handed cut):
        //   sum[Hx(k_bot) - Hx(k_top)] dx + sum[Hz(p0-1) - Hz(p1+1)] dz
        for (int i = pt.p0; i <= pt.p1; ++i) {
            float dx = spacing(p.sp_hx, i, p.dt);
            cur += (p.hx[idx3(i, pt.a_loop, pt.k_bot, p.nx, p.ny)]
                    - p.hx[idx3(i, pt.a_loop, pt.k_top, p.nx, p.ny)]) * dx;
        }
        for (int k = pt.k_top; k <= pt.k_bot; ++k) {
            float dz = spacing(p.sp_hz, k, p.dt);
            cur += (p.hz[idx3(pt.p0 - 1, pt.a_loop, k, p.nx, p.ny)]
                    - p.hz[idx3(pt.p1 + 1, pt.a_loop, k, p.nx, p.ny)]) * dz;
        }
    }
    p.vi[q * 2 + 0] = v;
    p.vi[q * 2 + 1] = pt.sign * cur;
}

__global__ void dft_accum(FfPorts p) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int total = p.n_ports * p.n_freq * 2;
    if (t >= total) return;
    int stream = t % 2;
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
    float *ex_, *ey_, *ez_;
    if (ff_yee3d_get_spacing_tables(g, &ex_, &ey_, &ez_, &p->sp_hx,
                                    &p->sp_hy, &p->sp_hz)) return -2;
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
                 const float* dz_cells, int axis, int a_loop, int p0, int p1,
                 int k_top, int k_bot, float sign, int excite) {
    if (!p || p->n_ports >= 16 || k_hi <= k_lo) return -1;
    if (p0 - 1 < 0 || (axis == 0 && p1 + 1 >= p->ny)
        || (axis == 1 && p1 + 1 >= p->nx)) return -2;
    Port& pt = p->ports[p->n_ports];
    pt.i = i; pt.j = j; pt.fi = fi; pt.fj = fj;
    pt.k_lo = k_lo; pt.k_hi = k_hi;
    pt.r_norm = r_norm;
    pt.axis = axis; pt.a_loop = a_loop; pt.p0 = p0; pt.p1 = p1;
    pt.k_top = k_top; pt.k_bot = k_bot;
    pt.sign = sign;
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

// debug: fetch the most recent per-step V,I samples (host copy)
int ff_ports_last_vi(FfPorts* p, float* out) {
    FF_CHECK(cudaMemcpy(out, p->vi, p->n_ports * 2 * sizeof(float),
                        cudaMemcpyDeviceToHost));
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
