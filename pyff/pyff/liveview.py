# SPDX-License-Identifier: Apache-2.0
"""Live solve viewer (P1.5 tier V2): CUDA raymarch of the running sim.

The volume never leaves the GPU - ff_render_frame raymarches |E| (and
opaque copper from the material map) straight from the live field
arrays; only the RGBA image (w*h*4 B) is copied out per displayed
frame.

    from pyff.liveview import LiveView
    lv = LiveView(sim, w=960, h=640, pec_id=2)
    for blk in range(n):
        sim.step(50, src=...)          # plus module hooks
        img = lv.frame(azim=30+blk, elev=25, emax=0.05)   # HxWx4 uint8

Interactive display: pyff.liveview.show_loop(...) uses matplotlib
blitting (~30 fps ceiling); headless benchmarking skips display.
"""

from __future__ import annotations

import ctypes
import time

import numpy as np

from .ffdtd import _fp


class LiveView:
    def __init__(self, sim, w=960, h=640, pec_id=2):
        self.lib = sim.lib
        self.sim = sim
        self.w, self.h = w, h
        for fn in ("ff_render_create", "ff_render_frame"):
            getattr(self.lib, fn).restype = ctypes.c_int
        self.ctx = ctypes.c_void_p()
        rc = self.lib.ff_render_create(ctypes.byref(self.ctx), sim.ctx,
                                       w, h, pec_id)
        if rc != 0:
            raise RuntimeError(f"ff_render_create rc={rc}")
        self._buf = np.zeros((h, w, 4), dtype=np.uint8)

    def frame(self, azim=35.0, elev=25.0, dist=1.6, emax=1.0):
        rc = self.lib.ff_render_frame(
            self.ctx, ctypes.c_float(azim), ctypes.c_float(elev),
            ctypes.c_float(dist), ctypes.c_float(emax),
            self._buf.ctypes.data_as(
                ctypes.POINTER(ctypes.c_ubyte)))
        assert rc == 0, rc
        return self._buf.copy()   # caller-owned; the internal buffer
                                  # is reused every frame

    def close(self):
        if self.ctx:
            self.lib.ff_render_destroy(self.ctx)
            self.ctx = None


def bench_live(sim, step_fn, nframes=60, steps_per_frame=50, **cam):
    """Returns (fps_total, fps_render_only) for solve+render loops."""
    lv = LiveView(sim, **{k: cam.pop(k) for k in ("w", "h", "pec_id")
                          if k in cam})
    lv.frame(**cam)                       # warm
    t0 = time.time()
    for q in range(nframes):
        step_fn(steps_per_frame)
        lv.frame(azim=35 + q, **cam)
    fps_total = nframes / (time.time() - t0)
    t0 = time.time()
    for q in range(nframes):
        lv.frame(azim=35 + q, **cam)
    fps_render = nframes / (time.time() - t0)
    lv.close()
    return fps_total, fps_render
