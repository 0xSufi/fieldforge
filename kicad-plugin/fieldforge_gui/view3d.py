# SPDX-License-Identifier: Apache-2.0
"""3D fields tab for the FieldForge plugin (P1.5 UI-2).

pyvistaqt QtInteractor hosting the same scene builder as ff-view:
copper solids, |E| slice + isosurface, Poynting streamlines, per-sheet
surface-current heatmaps, optional far-field lobes. Loads any
pyff.fielddump .h5 (single frame or a frames dir with a scrub slider).
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel,
                             QPushButton, QSlider, QVBoxLayout, QWidget)


class View3D(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        from pyvistaqt import QtInteractor

        v = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.open_btn = QPushButton("Open dump…")
        self.open_btn.clicked.connect(self._open_dialog)
        bar.addWidget(self.open_btn)
        bar.addWidget(QLabel("slice"))
        self.slice_combo = QComboBox()
        self.slice_combo.addItems(["y", "x", "z"])
        self.slice_combo.currentTextChanged.connect(
            lambda _t: self._rebuild())
        bar.addWidget(self.slice_combo)
        bar.addWidget(QLabel("iso"))
        self.iso_slider = QSlider(Qt.Orientation.Horizontal)
        self.iso_slider.setRange(0, 60)
        self.iso_slider.setValue(15)
        self.iso_slider.sliderReleased.connect(self._rebuild)
        bar.addWidget(self.iso_slider)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self._on_frame)
        bar.addWidget(QLabel("frame"))
        bar.addWidget(self.frame_slider, stretch=1)
        v.addLayout(bar)

        self.plotter = QtInteractor(self)
        v.addWidget(self.plotter, stretch=1)
        self.status = QLabel("no dump loaded — run a simulation with "
                             "field dumps or Open dump…")
        v.addWidget(self.status)
        self._frames: list[Path] = []

    # ---- loading ---------------------------------------------------------

    def _open_dialog(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Open field dump", "", "Field dumps (*.h5)")
        if p:
            self.load(Path(p))

    def load(self, path: Path):
        path = Path(path)
        if path.is_dir():
            self._frames = sorted(path.glob("frame_*.h5"))
        else:
            sib = sorted(path.parent.glob("frame_*.h5"))
            self._frames = sib if sib else [path]
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, max(len(self._frames) - 1, 0))
        self.frame_slider.setValue(len(self._frames) - 1)
        self.frame_slider.blockSignals(False)
        self._rebuild()

    # ---- rendering -------------------------------------------------------

    def _on_frame(self, _v):
        self._rebuild()

    def _rebuild(self):
        if not self._frames:
            return
        from pyff.ffview import build_scene, load_dump
        idx = min(self.frame_slider.value(), len(self._frames) - 1)
        d = load_dump(self._frames[idx])
        self.plotter.clear()
        build_scene(self.plotter, d,
                    iso=self.iso_slider.value() / 100.0 or None,
                    slice_axis=self.slice_combo.currentText())
        self.plotter.reset_camera()
        self.status.setText(
            f"{self._frames[idx].name}  (t_step {d['t_step']}, "
            f"{len(self._frames)} frames)")
