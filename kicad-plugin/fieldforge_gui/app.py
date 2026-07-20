# SPDX-License-Identifier: GPL-3.0-or-later
"""FieldForge panel: net picker -> extract -> simulate -> S-parameter plot.

OrthoRoute-style standalone PyQt6 app talking to a running KiCad over the
IPC API (kicad-python). Launch from a terminal (or as a KiCad API plugin
action, which sets KICAD_API_SOCKET/KICAD_API_TOKEN):

    python -m fieldforge_gui.app [--board /path/to/board.kicad_pcb]

With --board, a headless KiCad is launched via pyff.kicad_session (demo /
CI mode); without it, the app connects to the KiCad you already have open.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

# make pyff importable when running from the repo checkout
_REPO = Path(__file__).resolve().parent.parent.parent
for p in (str(_REPO / "pyff"),):
    if p not in sys.path:
        sys.path.insert(0, p)

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure


class SimWorker(QThread):
    """Extraction + N solver runs off the UI thread."""

    progress = pyqtSignal(str)
    finished_ok = pyqtSignal(object, object)   # (skrf.Network, meta dict)
    failed = pyqtSignal(str)

    def __init__(self, board, board_path, nets, ref_layer, fmax_hz, threads=8):
        super().__init__()
        self.board = board
        self.board_path = board_path
        self.nets = nets
        self.ref_layer = ref_layer
        self.fmax_hz = fmax_hz
        self.threads = threads

    def run(self):
        try:
            import tempfile

            from pyff.board_sim import build_board_simspec, ports_from_geometry
            from pyff.extract import extract_geometry
            from pyff.openems import run_openems
            from pyff.touchstone import assemble_network

            from pyff.board_sim import clip_geometry

            self.progress.emit(f"extracting nets {', '.join(self.nets)} ...")
            geometry, report = extract_geometry(
                self.board, self.nets + [g for g in ("GND",) if g not in self.nets],
                board_path=self.board_path)
            geometry = clip_geometry(geometry, self.nets, margin_mm=3.0)
            ref = None if self.ref_layer.startswith("auto") else self.ref_layer
            ports = ports_from_geometry(geometry, ref_layer=ref,
                                        nets=self.nets)
            if not ports:
                raise RuntimeError("no usable port sites found on the selected nets")
            self.progress.emit(
                f"extracted: {sum(len(c.polygons) for c in geometry.copper)} polygons, "
                f"{len(geometry.vias)} vias, {len(ports)} ports "
                f"(stackup: {report.stackup_source})")

            results = []
            with tempfile.TemporaryDirectory(prefix="ffgui-") as td:
                from dataclasses import replace as _replace

                for p in ports:
                    spec = build_board_simspec(
                        geometry, ports, excite_port=p.number,
                        fmax_hz=self.fmax_hz, name="gui",
                        refine_nets=self.nets)
                    # interactive quick mode: fast first look; batch runs
                    # (pyff.run_board) keep the strict -40 dB criterion.
                    # FF_GUI_STRICT=1 keeps strict criteria (demo/CI).
                    import os as _os

                    if not _os.environ.get("FF_GUI_STRICT"):
                        spec = _replace(spec, end_criteria_db=-30.0,
                                        max_timesteps=60_000)
                    cells = ((len(spec.grid_x) - 1) * (len(spec.grid_y) - 1)
                             * (len(spec.grid_z) - 1))
                    self.progress.emit(
                        f"solving excitation {p.number}/{len(ports)} "
                        f"({cells / 1e3:.0f}k cells) ...")
                    results.append(run_openems(spec, Path(td) / f"exc{p.number}",
                                               threads=self.threads))
            self.progress.emit("assembling S-parameters ...")
            net = assemble_network(results, name="fieldforge")
            meta = {"ports": len(ports), "assumed": report.assumed_fields}
            self.finished_ok.emit(net, meta)
        except Exception:
            self.failed.emit(traceback.format_exc())


class MainWindow(QMainWindow):
    def __init__(self, kicad, board, board_path: str):
        super().__init__()
        self.kicad = kicad
        self.board = board
        self.board_path = board_path
        self.worker = None
        self.network = None

        self.setWindowTitle("FieldForge — EM simulation for KiCad")
        self.resize(1280, 800)

        root = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(root)

        # ---- left: controls
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(QLabel(f"<b>Board:</b> {Path(board_path).name}"))

        self.filter_box = QLineEdit(placeholderText="filter nets…")
        self.filter_box.textChanged.connect(self._refill_nets)
        lv.addWidget(self.filter_box)

        self.net_list = QListWidget()
        self.net_list.setSelectionMode(
            QListWidget.SelectionMode.ExtendedSelection)
        lv.addWidget(self.net_list, stretch=1)

        row = QHBoxLayout()
        row.addWidget(QLabel("f max (GHz)"))
        self.fmax = QDoubleSpinBox(minimum=1.0, maximum=50.0, value=10.0)
        row.addWidget(self.fmax)
        row.addWidget(QLabel("reference"))
        self.ref_combo = QComboBox()
        row.addWidget(self.ref_combo)
        lv.addLayout(row)

        self.run_btn = QPushButton("▶  Extract && Simulate")
        self.run_btn.clicked.connect(self.run_sim)
        lv.addWidget(self.run_btn)

        self.log = QPlainTextEdit(readOnly=True, maximumBlockCount=500)
        lv.addWidget(self.log, stretch=1)

        # ---- right: tabs (S-parameters | 3D fields)
        from PyQt6.QtWidgets import QTabWidget
        self.fig = Figure(figsize=(7, 5), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        tabs = QTabWidget()
        tabs.addTab(self.canvas, "S-parameters")
        try:
            from .view3d import View3D
            self.view3d = View3D()
            tabs.addTab(self.view3d, "3D fields")
        except Exception as e:      # pyvistaqt missing etc - degrade
            self.view3d = None
            self.say(f"3D tab unavailable: {e}")
        root.addWidget(left)
        root.addWidget(tabs)
        root.setSizes([360, 920])

        self._all_nets: list[str] = []
        self._load_board_data()

    # ---- helpers ---------------------------------------------------------

    def say(self, msg: str):
        self.log.appendPlainText(msg)
        print(msg, flush=True)  # mirrored for headless demo/CI drivers

    def _load_board_data(self):
        nets = sorted(n.name for n in self.board.get_nets() if n.name)
        self._all_nets = nets
        self._refill_nets()
        import sys as _s
        _s.path.insert(0, str(_REPO / "pyff"))
        from pyff.extract import ExtractionReport, extract_stackup

        rep = ExtractionReport()
        stackup = extract_stackup(self.board, rep, board_path=self.board_path)
        coppers = [c.name for c in stackup.copper_layers()]
        self.ref_combo.addItems(["auto (nearest plane)"] + coppers)
        self.ref_combo.setCurrentIndex(0)
        self.say(f"connected: {len(nets)} nets, {len(coppers)} copper layers")

        # preselect KiCad's current selection if it holds nets
        try:
            selected = {getattr(item.net, "name", None)
                        for item in self.kicad.get_selection()
                        if hasattr(item, "net")}
            selected.discard(None)
            for i in range(self.net_list.count()):
                it = self.net_list.item(i)
                if it.text() in selected:
                    it.setSelected(True)
            if selected:
                self.say(f"preselected from KiCad: {', '.join(sorted(selected))}")
        except Exception:
            pass

    def _refill_nets(self):
        flt = self.filter_box.text().lower()
        current = {i.text() for i in self.net_list.selectedItems()}
        self.net_list.clear()
        for n in self._all_nets:
            if flt in n.lower():
                item = QListWidgetItem(n)
                self.net_list.addItem(item)
                if n in current:
                    item.setSelected(True)

    # ---- actions ---------------------------------------------------------

    def run_sim(self):
        nets = [i.text() for i in self.net_list.selectedItems()]
        if not nets:
            self.say("select at least one net")
            return
        self.run_btn.setEnabled(False)
        self.say(f"starting: nets={nets} fmax={self.fmax.value()} GHz")
        self.worker = SimWorker(
            self.board, self.board_path, nets,
            ref_layer=self.ref_combo.currentText(),
            fmax_hz=self.fmax.value() * 1e9)
        self.worker.progress.connect(self.say)
        self.worker.failed.connect(self._on_fail)
        self.worker.finished_ok.connect(self._on_done)
        self.worker.start()

    def _on_fail(self, tb: str):
        self.say("FAILED:\n" + tb[-1500:])
        self.run_btn.setEnabled(True)

    def _maybe_load_3d(self, out_dir):
        """Auto-load field dumps into the 3D tab when a run produced
        them (ffdtd runs with --dump; openEMS runs have none)."""
        if self.view3d is None:
            return
        from pathlib import Path as _P
        d = _P(out_dir)
        frames = sorted(d.glob("frame_*.h5")) or sorted(d.glob("*.h5"))
        if frames:
            self.view3d.load(frames[0].parent)
            self.say(f"3D fields loaded ({len(frames)} frame(s))")

    def _on_done(self, net, meta):
        self.network = net
        self.say(f"done: {net.nports}-port network, {len(net.f)} points")
        if meta.get("assumed"):
            self.say(f"note: assumed stackup fields: {meta['assumed']}")
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        import numpy as np

        f_ghz = net.f / 1e9
        n = net.nports
        for j in range(n):          # excitation
            for i in range(n):      # response
                label = f"S{i + 1}{j + 1}"
                style = "-" if i == j else "--"
                ax.plot(f_ghz, 20 * np.log10(np.abs(net.s[:, i, j]) + 1e-15),
                        style, label=label, linewidth=1.4)
        ax.set_xlabel("frequency (GHz)")
        ax.set_ylabel("dB")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncols=min(n, 4))
        ax.set_title("FieldForge S-parameters")
        self.canvas.draw_idle()
        self.run_btn.setEnabled(True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", help="open this .kicad_pcb headless (demo/CI mode)")
    ap.add_argument("--demo", help="comma-separated nets: preselect and auto-run")
    ap.add_argument("--demo-fmax", type=float, default=10.0)
    args = ap.parse_args()

    app = QApplication(sys.argv)

    if args.board:
        from pyff.kicad_session import KiCadHeadless

        session = KiCadHeadless(Path(args.board)).start()
        kicad = session.wait_and_connect()
        board = kicad.get_board()
        board_path = args.board
    else:
        from pyff.kicad_session import connect

        session = None
        kicad = connect()
        board = kicad.get_board()
        board_path = board.name

    win = MainWindow(kicad, board, board_path)
    win.show()

    if args.demo:
        from PyQt6.QtCore import QTimer

        demo_nets = [n.strip() for n in args.demo.split(",") if n.strip()]

        def _drive():
            win.fmax.setValue(args.demo_fmax)
            for i in range(win.net_list.count()):
                item = win.net_list.item(i)
                item.setSelected(item.text() in demo_nets)
            QTimer.singleShot(1200, win.run_btn.click)

        QTimer.singleShot(800, _drive)
    try:
        return app.exec()
    finally:
        if session is not None:
            session.stop()


if __name__ == "__main__":
    raise SystemExit(main())
