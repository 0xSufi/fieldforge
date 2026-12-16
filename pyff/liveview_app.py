# SPDX-License-Identifier: Apache-2.0
"""Interactive live-solve viewer (P1.5 V2 shell, UI-1).

    python3 -m pyff.liveview_app            # MSL demo scenario
    python3 -m pyff.liveview_app --selftest # headless CI exercise

Controls: drag = orbit, wheel = zoom, space = pause solve,
[ / ] = exposure (emax), r = reset camera, q = quit.

The CUDA raymarcher renders the RUNNING sim's fields (pyff.liveview);
this shell just blits RGBA frames into a QLabel and feeds mouse state
back - the volume never leaves the GPU.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def build_demo_sim():
    """MSL pulse scenario (mirrors gen_p15_view, shorter line)."""
    from .cpml import apply_cpml
    from .ffdtd import FF3D
    from .ffdtd_driver import grid_tables_from_lines
    import pyff.msl_sibc as MM

    nx, NY, NZ = 500, MM.NY, MM.NZ
    lines = [np.arange(n, dtype=float) * MM.SCALE for n in (nx, NY, NZ)]
    tab = grid_tables_from_lines(*lines)
    sim = FF3D(nx, NY, NZ)
    sim.set_dt(tab.dt_norm)
    yc = NY // 2
    y0, y1 = yc - MM.W_CELLS // 2, yc + MM.W_CELLS // 2
    mat = np.zeros((NZ, NY, nx), np.uint8)
    mat[MM.K_GND + 1:MM.K_STRIP, :, :] = 1
    mat[MM.K_STRIP, y0:y1, :] = 2
    mat[MM.K_GND, :, :] = 2
    sim.set_materials(mat.ravel(),
                      np.array([1.0, MM.EPS_R, -1.0], np.float32))
    apply_cpml(sim, tab, depths=(12, 12, 12, 12, 0, 12))
    dt = tab.dt_norm
    tu = MM.SCALE / MM.C0
    ns = 200000
    tt = np.arange(ns)
    fcn, bwn = 1.05e10 * tu, 1.9e10 * tu
    # repeating bursts so the demo stays alive indefinitely
    period = 4000
    ph = (tt % period) * dt
    t0 = 3.2 / bwn
    src = (np.exp(-(((ph - t0) * bwn / 2) ** 2))
           * np.sin(2 * np.pi * fcn * ph)).astype(np.float32)
    state = {"t": 0}

    def step_fn(n):
        w = src[state["t"] % ns:state["t"] % ns + n]
        if len(w) < n:
            w = np.zeros(n, np.float32)
        sim.step(n, src=(FF3D.EZ, 100, yc, MM.K_GND + 3, w))
        state["t"] += n

    return sim, step_fn


class LiveWindow:
    def __init__(self, sim, step_fn, w=960, h=640, emax=0.03,
                 steps_per_tick=40):
        from PyQt6.QtCore import Qt, QTimer
        from PyQt6.QtGui import QImage, QPixmap
        from PyQt6.QtWidgets import (QApplication, QLabel, QMainWindow,
                                     QStatusBar)

        from .liveview import LiveView

        self.app = QApplication.instance() or QApplication(sys.argv)
        self.sim, self.step_fn = sim, step_fn
        self.lv = LiveView(sim, w=w, h=h, pec_id=2)
        self.w, self.h = w, h
        self.azim, self.elev, self.dist = 35.0, 26.0, 1.5
        self.emax = emax
        self.paused = False
        self.spt = steps_per_tick
        self._drag = None
        self._Qt = Qt
        self._QImage, self._QPixmap = QImage, QPixmap

        self.win = QMainWindow()
        self.win.setWindowTitle("FieldForge live")
        self.label = QLabel()
        self.label.setMouseTracking(True)
        self.win.setCentralWidget(self.label)
        self.status = QStatusBar()
        self.win.setStatusBar(self.status)
        self.win.resize(w, h + 24)
        self.label.mousePressEvent = self._press
        self.label.mouseMoveEvent = self._move
        self.label.wheelEvent = self._wheel
        self.win.keyPressEvent = self._key
        self.timer = QTimer()
        self.timer.timeout.connect(self.tick)
        self._frames = 0

    def _press(self, ev):
        self._drag = (ev.position().x(), ev.position().y())

    def _move(self, ev):
        if ev.buttons() and self._drag:
            x, y = ev.position().x(), ev.position().y()
            self.azim += 0.4 * (x - self._drag[0])
            self.elev = float(np.clip(
                self.elev + 0.4 * (y - self._drag[1]), -85, 85))
            self._drag = (x, y)

    def _wheel(self, ev):
        self.dist = float(np.clip(
            self.dist * (0.9 if ev.angleDelta().y() > 0 else 1.1),
            0.4, 6.0))

    def _key(self, ev):
        k = ev.text()
        if k == " ":
            self.paused = not self.paused
        elif k == "[":
            self.emax *= 1.5
        elif k == "]":
            self.emax /= 1.5
        elif k == "r":
            self.azim, self.elev, self.dist = 35.0, 26.0, 1.5
        elif k == "q":
            self.win.close()

    def tick(self):
        if not self.paused:
            self.step_fn(self.spt)
        img = self.lv.frame(azim=self.azim, elev=self.elev,
                            dist=self.dist, emax=self.emax)
        qi = self._QImage(img.data, self.w, self.h, 4 * self.w,
                          self._QImage.Format.Format_RGBA8888)
        self.label.setPixmap(self._QPixmap.fromImage(qi))
        self._frames += 1
        self.status.showMessage(
            f"az {self.azim:.0f} el {self.elev:.0f} "
            f"dist {self.dist:.2f} emax {self.emax:.3g} "
            f"{'PAUSED' if self.paused else 'solving'} "
            f"frame {self._frames}")
        self._last_img = img

    def run(self, interval_ms=33):
        self.win.show()
        self.timer.start(interval_ms)
        return self.app.exec()

    def close(self):
        self.timer.stop()
        self.lv.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--steps-per-tick", type=int, default=40)
    a = ap.parse_args(argv)

    sim, step_fn = build_demo_sim()
    if a.selftest:
        # headless: exercise the tick path without exec()
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        win = LiveWindow(sim, step_fn, steps_per_tick=a.steps_per_tick)
        for q in range(5):
            win.tick()
        img = win._last_img
        assert img.shape[2] == 4 and img[:, :, :3].std() > 1.0
        win._key(type("E", (), {"text": lambda self: " "})())
        win.tick()                      # paused tick still renders
        win.close()
        sim.close()
        print("liveview_app selftest OK (5 ticks + pause)")
        return 0
    win = LiveWindow(sim, step_fn, steps_per_tick=a.steps_per_tick)
    rc = win.run()
    win.close()
    sim.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
