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

}  // extern "C"
