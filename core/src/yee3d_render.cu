// SPDX-License-Identifier: Apache-2.0
// Live volume renderer (P1.5 tier V2, ff-p12-main lane).
//
// Raymarches |E| DIRECTLY from the live field arrays of a running
// ff_yee3d simulation - no volume copy, no GL interop; only the
// rendered RGBA image (w*h*4 bytes) crosses to the host. Orbit camera,
// emission-absorption transfer function on log|E|, optional copper
// overlay from the material volume (PEC id rendered opaque).
//
// Composition: ff_render_create(yee_ctx, w, h) once; per displayed
// frame ff_render_frame(rctx, azim, elev, dist, emax, out_rgba) at any
// point between solver steps (same stream, so it sees a consistent
// field state).

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

extern "C" {
int ff_yee3d_get_fields(void*, float**, float**, float**, float**, float**,
                        float**);
int ff_yee3d_get_meta(void*, int*, int*, int*, float*);
int ff_yee3d_get_material_map(void*, unsigned char**);
}

namespace {

struct RenderCtx {
    const float *ex, *ey, *ez;
    const unsigned char* mat;
    int nx, ny, nz, w, h;
    unsigned char* img;         // device RGBA
    unsigned char pec_id;
};

struct Cam {
    float ox, oy, oz;           // eye
    float fx, fy, fz;           // forward
    float rx, ry, rz;           // right
    float ux, uy, uz;           // up
    float emax;
};

__device__ __forceinline__ float emag_at(const RenderCtx& c, int i, int j,
                                         int k) {
    long long idx = (long long)i + (long long)c.nx *
                    ((long long)j + (long long)c.ny * k);
    float ex = c.ex[idx], ey = c.ey[idx], ez = c.ez[idx];
    return sqrtf(ex * ex + ey * ey + ez * ez);
}

__global__ void render_k(RenderCtx c, Cam cam) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= c.w || py >= c.h) return;

    const float u = (2.f * px / c.w - 1.f) * 1.2f * c.w / c.h;
    const float v = (1.f - 2.f * py / c.h) * 1.2f;
    float dx = cam.fx + u * cam.rx + v * cam.ux;
    float dy = cam.fy + u * cam.ry + v * cam.uy;
    float dz = cam.fz + u * cam.rz + v * cam.uz;
    const float dn = rsqrtf(dx * dx + dy * dy + dz * dz);
    dx *= dn; dy *= dn; dz *= dn;

    // slab intersection with the volume [0,nx)x[0,ny)x[0,nz)
    float t0 = 0.f, t1 = 1e30f;
    const float o[3] = {cam.ox, cam.oy, cam.oz};
    const float d[3] = {dx, dy, dz};
    const float ext[3] = {(float)c.nx - 1, (float)c.ny - 1,
                          (float)c.nz - 1};
    for (int a = 0; a < 3; ++a) {
        const float inv = 1.f / (fabsf(d[a]) > 1e-8f ? d[a] : 1e-8f);
        float ta = (0.f - o[a]) * inv, tb = (ext[a] - o[a]) * inv;
        if (ta > tb) { const float tmp = ta; ta = tb; tb = tmp; }
        t0 = fmaxf(t0, ta);
        t1 = fminf(t1, tb);
    }
    float r = 0.f, g = 0.f, b = 0.f, T = 1.f;
    if (t0 < t1) {
        const float step = 1.0f;
        const float log_lo = logf(1e-4f * cam.emax + 1e-30f);
        const float log_hi = logf(cam.emax + 1e-30f);
        for (float t = t0; t < t1 && T > 0.02f; t += step) {
            const int i = (int)(o[0] + t * d[0]);
            const int j = (int)(o[1] + t * d[1]);
            const int k = (int)(o[2] + t * d[2]);
            if (i < 0 || j < 0 || k < 0 || i >= c.nx || j >= c.ny ||
                k >= c.nz)
                continue;
            if (c.mat) {
                long long idx = (long long)i + (long long)c.nx *
                                ((long long)j + (long long)c.ny * k);
                if (c.mat[idx] == c.pec_id) {   // opaque copper
                    r += T * 0.72f; g += T * 0.45f; b += T * 0.20f;
                    T = 0.f;
                    break;
                }
            }
            const float e = emag_at(c, i, j, k);
            float s = (logf(e + 1e-30f) - log_lo) / (log_hi - log_lo);
            s = fminf(fmaxf(s, 0.f), 1.f);
            if (s <= 0.f) continue;
            const float a_s = 0.06f * s;             // absorption
            // viridis-ish ramp
            const float cr = fminf(1.f, 2.4f * s - 0.6f > 0 ?
                                   2.4f * s - 0.6f : 0.f);
            const float cg = s;
            const float cb2 = fminf(1.f, 1.4f - 1.2f * s);
            r += T * a_s * cr;
            g += T * a_s * cg;
            b += T * a_s * cb2;
            T *= (1.f - a_s);
        }
    }
    const float bg = 0.08f;
    r += T * bg; g += T * bg; b += T * bg;
    unsigned char* px4 = c.img + 4ll * (py * c.w + px);
    px4[0] = (unsigned char)(255.f * fminf(r, 1.f));
    px4[1] = (unsigned char)(255.f * fminf(g, 1.f));
    px4[2] = (unsigned char)(255.f * fminf(b, 1.f));
    px4[3] = 255;
}

}  // namespace

extern "C" {

int ff_render_create(void** out, void* yee_ctx, int w, int h,
                     int pec_id) {
    if (!out || !yee_ctx || w < 16 || h < 16) return -1;
    RenderCtx* c = (RenderCtx*)std::calloc(1, sizeof(RenderCtx));
    float *hx, *hy, *hz;
    float dt;
    float *ex, *ey, *ez;
    if (ff_yee3d_get_fields(yee_ctx, &ex, &ey, &ez, &hx, &hy, &hz) ||
        ff_yee3d_get_meta(yee_ctx, &c->nx, &c->ny, &c->nz, &dt)) {
        std::free(c);
        return -2;
    }
    c->ex = ex; c->ey = ey; c->ez = ez;
    unsigned char* mat = nullptr;
    ff_yee3d_get_material_map(yee_ctx, &mat);
    c->mat = mat;
    c->pec_id = (unsigned char)pec_id;
    c->w = w; c->h = h;
    if (cudaMalloc(&c->img, (size_t)w * h * 4) != cudaSuccess) {
        std::free(c);
        return -3;
    }
    *out = c;
    return 0;
}

int ff_render_frame(void* rctx, float azim_deg, float elev_deg,
                    float dist_factor, float emax,
                    unsigned char* host_rgba) {
    RenderCtx* c = (RenderCtx*)rctx;
    const float cx = 0.5f * c->nx, cy = 0.5f * c->ny, cz = 0.5f * c->nz;
    const float R = dist_factor * sqrtf(cx * cx + cy * cy + cz * cz);
    const float az = azim_deg * 0.017453293f;
    const float el = elev_deg * 0.017453293f;
    Cam cam;
    cam.ox = cx + R * cosf(el) * cosf(az);
    cam.oy = cy + R * cosf(el) * sinf(az);
    cam.oz = cz + R * sinf(el);
    float fx = cx - cam.ox, fy = cy - cam.oy, fz = cz - cam.oz;
    const float fn = rsqrtf(fx * fx + fy * fy + fz * fz);
    cam.fx = fx * fn; cam.fy = fy * fn; cam.fz = fz * fn;
    // right = f x zhat ; up = right x f
    cam.rx = cam.fy; cam.ry = -cam.fx; cam.rz = 0.f;
    const float rn = rsqrtf(cam.rx * cam.rx + cam.ry * cam.ry + 1e-12f);
    cam.rx *= rn; cam.ry *= rn;
    cam.ux = cam.ry * cam.fz - cam.rz * cam.fy;
    cam.uy = cam.rz * cam.fx - cam.rx * cam.fz;
    cam.uz = cam.rx * cam.fy - cam.ry * cam.fx;
    cam.emax = emax > 0.f ? emax : 1.f;
    dim3 blk(16, 16);
    dim3 grd((c->w + 15) / 16, (c->h + 15) / 16);
    render_k<<<grd, blk>>>(*c, cam);
    if (host_rgba) {
        if (cudaMemcpy(host_rgba, c->img, (size_t)c->w * c->h * 4,
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return -2;
    }
    return (int)cudaGetLastError();
}

void ff_render_destroy(void* rctx) {
    RenderCtx* c = (RenderCtx*)rctx;
    if (!c) return;
    if (c->img) cudaFree(c->img);
    std::free(c);
}

}  // extern "C"
