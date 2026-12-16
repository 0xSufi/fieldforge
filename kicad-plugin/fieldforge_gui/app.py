# SPDX-License-Identifier: GPL-3.0-or-later
"""FieldForge panel: net picker -> extract -> simulate -> S-parameter plot.

Three solver backends behind one request API (pyff.run_request): the
openEMS reference FDTD, the in-house GPU FDTD, and the shielded-MoM
product loop (band synthesis + mixed-mode pairs). The panel shows each
run's quality block - band mode, passivity, reciprocity, box-mode and
grid warnings - next to the plot.

OrthoRoute-style standalone PyQt6 app talking to a running KiCad over the
IPC API (kicad-python). Launch from a terminal (or as a KiCad API plugin
action, which sets KICAD_API_SOCKET/KICAD_API_TOKEN):

    python -m fieldforge_gui.app [--board /path/to/board.kicad_pcb]

With --board, a headless KiCad is launched via pyff.kicad_session (demo /
CI mode); without it, the app connects to the KiCad you already have open.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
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

from .request import build_request


class SimWorker(QThread):
    """Extraction + one pyff.run_request solve off the UI thread."""

    progress = pyqtSignal(str)
    finished_ok = pyqtSignal(object, object)   # (RunResult, meta dict)
    failed = pyqtSignal(str)

    def __init__(self, board, board_path, request):
        super().__init__()
        self.board = board
        self.board_path = board_path
        self.request = request      # pyff.run_request.RunRequest

    def run(self):
        try:
            from pyff.extract import extract_geometry
            from pyff.run_request import run

            nets = list(self.request.nets)
            self.progress.emit(f"extracting nets {', '.join(nets)} ...")
            geometry, report = extract_geometry(
                self.board, nets + [g for g in ("GND",) if g not in nets],
                board_path=self.board_path)
            self.progress.emit(
                f"extracted: {sum(len(c.polygons) for c in geometry.copper)} "
                f"polygons, {len(geometry.vias)} vias "
                f"(stackup: {report.stackup_source})")
            result = run(self.request, geometry,
                         progress=self.progress.emit)
            meta = {"assumed": report.assumed_fields}
            self.finished_ok.emit(result, meta)
        except Exception:
            self.failed.emit(traceback.format_exc())


class MainWindow(QMainWindow):
    def __init__(self, kicad, board, board_path: str, enable_3d=True):
        super().__init__()
        self.kicad = kicad
        self.board = board
        self.board_path = board_path
        self.worker = None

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

        brow = QHBoxLayout()
        brow.addWidget(QLabel("solver"))
        self.backend_combo = QComboBox()
        self._fill_backends()
        self.backend_combo.currentIndexChanged.connect(self._sync_controls)
        brow.addWidget(self.backend_combo, stretch=1)
        lv.addLayout(brow)

        row = QHBoxLayout()
        row.addWidget(QLabel("f min"))
        self.fmin = QDoubleSpinBox(minimum=0.05, maximum=50.0, value=0.5,
                                   decimals=2)
        self.fmin.setToolTip("MoM band start (GHz). The FDTD solvers are "
                             "broadband and ignore it.")
        row.addWidget(self.fmin)
        row.addWidget(QLabel("f max (GHz)"))
        self.fmax = QDoubleSpinBox(minimum=1.0, maximum=50.0, value=10.0)
        row.addWidget(self.fmax)
        lv.addLayout(row)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("reference"))
        self.ref_combo = QComboBox()
        self.ref_combo.setToolTip("FDTD port reference plane. MoM picks "
                                  "reference planes from the stackup.")
        row2.addWidget(self.ref_combo, stretch=1)
        self.diff_box = QCheckBox("diff pair")
        self.diff_box.setToolTip("MoM, exactly two nets selected: also "
                                 "write mixed-mode SDD/SCC.")
        row2.addWidget(self.diff_box)
        lv.addLayout(row2)

        self.run_btn = QPushButton("▶  Extract && Simulate")
        self.run_btn.clicked.connect(self.run_sim)
        lv.addWidget(self.run_btn)

        self.quality = QLabel("")
        self.quality.setWordWrap(True)
        self.quality.setTextFormat(Qt.TextFormat.RichText)
        lv.addWidget(self.quality)

        self.log = QPlainTextEdit(readOnly=True, maximumBlockCount=500)
        lv.addWidget(self.log, stretch=1)

        # ---- right: tabs (S-parameters | 3D fields)
        from PyQt6.QtWidgets import QTabWidget
        self.fig = Figure(figsize=(7, 5), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        tabs = QTabWidget()
        tabs.addTab(self.canvas, "S-parameters")
        self.view3d = None
        # VTK embeds a native GL window: under Qt's offscreen platform
        # (and some Xvfb/GLX stacks) that aborts the PROCESS with an X
        # error no try/except can catch - so it is opt-out, and off
        # automatically when there is no real window system.
        if enable_3d and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            try:
                from .view3d import View3D
                self.view3d = View3D()
                tabs.addTab(self.view3d, "3D fields")
            except Exception as e:      # pyvistaqt missing etc - degrade
                self.say(f"3D tab unavailable: {e}")
        root.addWidget(left)
        root.addWidget(tabs)
        root.setSizes([360, 920])

        self._all_nets: list[str] = []
        self.out_dir = None         # None -> a temp dir per run
        self.strict = bool(os.environ.get("FF_GUI_STRICT"))
        self.result = None
        self.net_list.itemSelectionChanged.connect(self._sync_controls)
        self._load_board_data()
        self._sync_controls()

    # ---- helpers ---------------------------------------------------------

    def say(self, msg: str):
        self.log.appendPlainText(msg)
        print(msg, flush=True)  # mirrored for headless demo/CI drivers

    def _fill_backends(self):
        """One entry per backend; the ones this machine cannot run are
        listed with the reason and disabled, not hidden."""
        from pyff.run_request import BACKENDS, available_backends

        label = {"openems": "openEMS (reference FDTD)",
                 "ffdtd": "FieldForge GPU FDTD",
                 "mom": "Shielded MoM (band + diff pairs)"}
        avail = available_backends()
        model = self.backend_combo.model()
        first_ok = None
        for i, b in enumerate(BACKENDS):
            ok, reason = avail[b]
            text = label[b] if ok else f"{label[b]} - unavailable: {reason}"
            self.backend_combo.addItem(text, userData=b)
            if not ok:
                model.item(i).setEnabled(False)
            elif first_ok is None:
                first_ok = i
        if first_ok is not None:
            self.backend_combo.setCurrentIndex(first_ok)

    def backend(self) -> str:
        return self.backend_combo.currentData()

    def set_backend(self, name: str) -> bool:
        i = self.backend_combo.findData(name)
        if i < 0 or not self.backend_combo.model().item(i).isEnabled():
            return False
        self.backend_combo.setCurrentIndex(i)
        return True

    def _sync_controls(self):
        is_mom = self.backend() == "mom"
        self.fmin.setEnabled(is_mom)
        self.ref_combo.setEnabled(not is_mom)
        two = len(self.net_list.selectedItems()) == 2
        self.diff_box.setEnabled(is_mom and two)

    def _load_board_data(self):
        nets = sorted(n.name for n in self.board.get_nets() if n.name)
        self._all_nets = nets
        self._refill_nets()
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
        try:
            request = build_request(
                self.backend(), nets, self.fmin.value(), self.fmax.value(),
                self.ref_combo.currentText(),
                diff=self.diff_box.isChecked() and self.diff_box.isEnabled(),
                out_dir=self.out_dir, strict=self.strict)
        except ValueError as e:
            self.say(f"cannot start: {e}")
            return
        self.run_btn.setEnabled(False)
        self.quality.setText("")
        self.say(f"starting: backend={request.backend} nets={nets} "
                 f"band={request.f_min_hz / 1e9:g}-"
                 f"{request.f_max_hz / 1e9:g} GHz"
                 + (" diff" if request.diff_pair else ""))
        self.worker = SimWorker(self.board, self.board_path, request)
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

    def _on_done(self, result, meta):
        import numpy as np

        from .quality import quality_html, trust_verdict

        self.result = result
        f_ghz = result.freq_hz / 1e9
        n = result.n_ports
        self.say(f"done: {n}-port network, {len(f_ghz)} points "
                 f"-> {result.touchstone}")
        if meta.get("assumed"):
            self.say(f"note: assumed stackup fields: {meta['assumed']}")
        self.say(f"quality: {trust_verdict(result)} "
                 f"(band_mode={result.quality.get('band_mode')}, "
                 f"passivity_sv={result.quality['passivity_sv']:.4f}, "
                 f"recip={result.quality['recip']:.2e})")
        self.quality.setText(quality_html(result))
        self._maybe_load_3d(result.touchstone.parent)

        self.fig.clear()
        mm = result.mixed_mode
        ax = self.fig.add_subplot(1, 2 if mm else 1, 1)
        marker = "o" if len(f_ghz) < 30 else None   # sparse = solved pts
        for j in range(n):          # excitation
            for i in range(n):      # response
                ax.plot(f_ghz,
                        20 * np.log10(np.abs(result.s[:, i, j]) + 1e-15),
                        "-" if i == j else "--", marker=marker,
                        markersize=3, label=f"S{i + 1}{j + 1}",
                        linewidth=1.4)
        ax.set_xlabel("frequency (GHz)")
        ax.set_ylabel("dB")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncols=min(n, 4))
        ax.set_title(f"S-parameters ({result.backend})")
        if mm:
            ax2 = self.fig.add_subplot(1, 2, 2)
            lab = mm["labels"]
            for j, lj in enumerate(lab):
                for i, li in enumerate(lab):
                    if li[0] != lj[0]:
                        continue        # mode conversion: keep it legible
                    ax2.plot(f_ghz, 20 * np.log10(
                        np.abs(mm["s"][:, i, j]) + 1e-15),
                        "-" if i == j else "--", marker=marker,
                        markersize=3, linewidth=1.4,
                        label=f"S{li[0]}{lj[0]}{li[1:]}{lj[1:]}")
            ax2.set_xlabel("frequency (GHz)")
            ax2.grid(alpha=0.3)
            ax2.legend(fontsize=8, ncols=2)
            ax2.set_title("mixed-mode (DD ref 100, CC ref 25 ohm)")
        self.canvas.draw_idle()
        self.run_btn.setEnabled(True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", help="open this .kicad_pcb headless (demo/CI mode)")
    ap.add_argument("--demo", help="comma-separated nets: preselect and auto-run")
    ap.add_argument("--demo-fmax", type=float, default=10.0)
    ap.add_argument("--demo-fmin", type=float, default=0.5,
                    help="band start in GHz (MoM backend)")
    ap.add_argument("--backend", choices=("openems", "ffdtd", "mom"),
                    help="preselect the solver backend")
    ap.add_argument("--diff", action="store_true",
                    help="demo: treat the two demo nets as a diff pair")
    ap.add_argument("--out", help="write results here instead of a "
                                  "temp dir")
    ap.add_argument("--no-3d", action="store_true",
                    help="skip the VTK 3D-fields tab (headless/CI)")
    ap.add_argument("--quit-when-done", action="store_true",
                    help="demo: exit after the run (0 ok, 1 failed)")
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

    win = MainWindow(kicad, board, board_path, enable_3d=not args.no_3d)
    if args.out:
        win.out_dir = Path(args.out)
    if args.backend and not win.set_backend(args.backend):
        win.say(f"backend {args.backend!r} is not available here")
        if args.quit_when_done:
            if session is not None:
                session.stop()
            return 2
    win.show()
    status = {"rc": 0}

    if args.demo:
        from PyQt6.QtCore import QTimer

        demo_nets = [n.strip() for n in args.demo.split(",") if n.strip()]

        def _drive():
            win.fmax.setValue(args.demo_fmax)
            win.fmin.setValue(args.demo_fmin)
            for i in range(win.net_list.count()):
                item = win.net_list.item(i)
                item.setSelected(item.text() in demo_nets)
            win.diff_box.setChecked(bool(args.diff))

            def _start():
                win.run_btn.click()
                if win.worker is None:          # nothing started
                    status["rc"] = 1
                    if args.quit_when_done:
                        app.quit()
                    return
                if args.quit_when_done:
                    def _fail(_tb):
                        status["rc"] = 1
                        QTimer.singleShot(200, app.quit)
                    win.worker.failed.connect(_fail)
                    win.worker.finished_ok.connect(
                        lambda *_a: QTimer.singleShot(200, app.quit))

            QTimer.singleShot(1200, _start)

        QTimer.singleShot(800, _drive)
    try:
        rc = app.exec()
        return rc or status["rc"]
    finally:
        if session is not None:
            session.stop()


if __name__ == "__main__":
    raise SystemExit(main())
