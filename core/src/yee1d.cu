// SPDX-License-Identifier: Apache-2.0
// ffdtd P0.9 skeleton: 1D Yee engine with a C ABI, the seed of the P1
// kernel family. Normalized units (eta0 = 1); with Courant number S = 1 the
// scheme advects pulses exactly one cell per step (the unit-test gate).
//
// Grid layout (standard 1D Yee):
//   E[i] at x = i,  H[i] at x = i + 1/2
//   H[i] += S * (E[i+1] - E[i])
//   E[i] += S * (H[i] - H[i-1])
// PEC terminations at both ends (E[0] = E[n-1] = 0 held).

#include <cuda_runtime.h>

#include <cstdio>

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

__global__ void update_h(float* __restrict__ h, const float* __restrict__ e,
                         int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n - 1) {
        h[i] += s * (e[i + 1] - e[i]);
    }
}

__global__ void update_e(float* __restrict__ e, const float* __restrict__ h,
                         int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1 && i < n - 1) {
        e[i] += s * (h[i] - h[i - 1]);
    }
}

__global__ void add_source(float* e, int idx, float value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        e[idx] += value;
    }
}

}  // namespace

extern "C" {

// Run a 1D vacuum Yee simulation.
//  n:        number of E nodes
//  steps:    number of full leapfrog timesteps
//  courant:  S = c*dt/dx (1.0 = magic timestep)
//  src_idx:  soft-source E index (<0 = no source)
//  src:      per-step source values (may be null when src_idx < 0)
//  e_out/h_out: n floats each, filled with final fields
// Returns 0 on success, CUDA error code otherwise.
int ff_yee1d_run(int n, int steps, float courant, int src_idx,
                 const float* src, float* e_out, float* h_out) {
    if (n < 3 || steps < 0) return -1;

    float *d_e = nullptr, *d_h = nullptr;
    FF_CHECK(cudaMalloc(&d_e, n * sizeof(float)));
    FF_CHECK(cudaMalloc(&d_h, n * sizeof(float)));
    FF_CHECK(cudaMemset(d_e, 0, n * sizeof(float)));
    FF_CHECK(cudaMemset(d_h, 0, n * sizeof(float)));

    const int block = 256;
    const int grid = (n + block - 1) / block;

    for (int t = 0; t < steps; ++t) {
        update_h<<<grid, block>>>(d_h, d_e, n, courant);
        update_e<<<grid, block>>>(d_e, d_h, n, courant);
        if (src_idx >= 0 && src != nullptr) {
            add_source<<<1, 1>>>(d_e, src_idx, src[t]);
        }
    }
    FF_CHECK(cudaGetLastError());
    FF_CHECK(cudaMemcpy(e_out, d_e, n * sizeof(float), cudaMemcpyDeviceToHost));
    FF_CHECK(cudaMemcpy(h_out, d_h, n * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_e);
    cudaFree(d_h);
    return 0;
}

// Introspection helpers for the test harness / CI matrix.
int ff_cuda_device_count(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

int ff_cuda_compute_capability(int device) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return -1;
    return prop.major * 10 + prop.minor;
}

}  // extern "C"
