// SPDX-License-Identifier: Apache-2.0
// Halo-plane pack/unpack for P1.3 multi-GPU domain decomposition
// (single-GPU prep: kernels + roundtrip tests land BEFORE the NVLink
// bridge is installed; dual-GPU exchange wires these to cudaMemcpyPeer
// once P2P exists).
//
// Decomposition is along z. Each rank owns planes [z0, z1) plus one
// ghost plane per neighbor side. Per step, a rank sends its boundary
// H planes (after update_h) and E planes (after update_e) and receives
// the neighbor's into its ghosts. pack/unpack move one z-plane of the
// three E or H components into/from a contiguous buffer
// (3 * nx * ny floats).

#include <cuda_runtime.h>

#include <cstdlib>

extern "C" {
int ff_yee3d_get_fields(void*, float**, float**, float**, float**, float**,
                        float**);
int ff_yee3d_get_meta(void*, int*, int*, int*, float*);
}

namespace {

__global__ void plane_copy(float* a, float* b, float* c,
                           float* buf, long long plane, long long off,
                           int pack) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= plane) return;
    if (pack) {
        buf[t] = a[off + t];
        buf[plane + t] = b[off + t];
        buf[2 * plane + t] = c[off + t];
    } else {
        a[off + t] = buf[t];
        b[off + t] = buf[plane + t];
        c[off + t] = buf[2 * plane + t];
    }
}

// x-plane (fixed i): x-fastest layout makes addr = i + nx*t as t runs
// over (j + ny*k) - a constant-stride gather. y-plane (fixed j):
// addr = (t%nx) + nx*(j + ny*(t/nx)).
__global__ void plane_copy_axis(float* a, float* b, float* c,
                                float* buf, long long plane, int axis,
                                int idx, int nx, int ny, int pack) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= plane) return;
    long long addr;
    if (axis == 0) {
        addr = (long long)idx + (long long)nx * t;
    } else {  // axis == 1
        addr = (t % nx) + (long long)nx * ((long long)idx
               + (long long)ny * (t / nx));
    }
    if (pack) {
        buf[t] = a[addr];
        buf[plane + t] = b[addr];
        buf[2 * plane + t] = c[addr];
    } else {
        a[addr] = buf[t];
        b[addr] = buf[plane + t];
        c[addr] = buf[2 * plane + t];
    }
}

}  // namespace

extern "C" {

// which: 0 = E components, 1 = H components. buf: device, 3*nx*ny floats.
static int halo_op(void* yee_ctx, int which, int k, float* buf, int pack) {
    float *ex, *ey, *ez, *hx, *hy, *hz;
    int nx, ny, nz;
    float dt;
    if (ff_yee3d_get_fields(yee_ctx, &ex, &ey, &ez, &hx, &hy, &hz) ||
        ff_yee3d_get_meta(yee_ctx, &nx, &ny, &nz, &dt))
        return -1;
    if (k < 0 || k >= nz || !buf) return -2;
    long long plane = (long long)nx * ny;
    long long off = (long long)k * plane;
    float* A = which ? hx : ex;
    float* B = which ? hy : ey;
    float* C = which ? hz : ez;
    int grid = (int)((plane + 255) / 256);
    plane_copy<<<grid, 256>>>(A, B, C, buf, plane, off, pack);
    return (int)cudaGetLastError();
}

int ff_halo_pack(void* yee_ctx, int which, int k, float* dev_buf) {
    return halo_op(yee_ctx, which, k, dev_buf, 1);
}

int ff_halo_unpack(void* yee_ctx, int which, int k, float* dev_buf) {
    return halo_op(yee_ctx, which, k, dev_buf, 0);
}

// Axis-agnostic variant (P2 x-split for flat boards). axis: 0=x, 1=y,
// 2=z; idx = plane index on that axis. buf: 3 * plane floats where
// plane is the product of the two other dims. z falls through to the
// contiguous fast path above.
static int halo_op_axis(void* yee_ctx, int which, int axis, int idx,
                        float* buf, int pack) {
    if (axis == 2) return halo_op(yee_ctx, which, idx, buf, pack);
    float *ex, *ey, *ez, *hx, *hy, *hz;
    int nx, ny, nz;
    float dt;
    if (ff_yee3d_get_fields(yee_ctx, &ex, &ey, &ez, &hx, &hy, &hz) ||
        ff_yee3d_get_meta(yee_ctx, &nx, &ny, &nz, &dt))
        return -1;
    int n_axis = axis == 0 ? nx : ny;
    if (axis < 0 || axis > 1 || idx < 0 || idx >= n_axis || !buf)
        return -2;
    long long plane = axis == 0 ? (long long)ny * nz
                                : (long long)nx * nz;
    float* A = which ? hx : ex;
    float* B = which ? hy : ey;
    float* C = which ? hz : ez;
    int grid = (int)((plane + 255) / 256);
    plane_copy_axis<<<grid, 256>>>(A, B, C, buf, plane, axis, idx,
                                   nx, ny, pack);
    return (int)cudaGetLastError();
}

int ff_halo_pack_axis(void* yee_ctx, int which, int axis, int idx,
                      float* dev_buf) {
    return halo_op_axis(yee_ctx, which, axis, idx, dev_buf, 1);
}

int ff_halo_unpack_axis(void* yee_ctx, int which, int axis, int idx,
                        float* dev_buf) {
    return halo_op_axis(yee_ctx, which, axis, idx, dev_buf, 0);
}

}  // extern "C"
