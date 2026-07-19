# SPDX-License-Identifier: Apache-2.0
"""P0.3 validation report: extraction stats + geometry renders.

Regenerate with:  python validation/report_extract.py
Writes validation/reports/p03_extract.json and p03_extract_<board>.png.
The PNGs are the eyeball check that extracted copper looks like the board.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "pyff"))

TB = REPO.parent / "test-boards"
REPORTS = REPO / "validation" / "reports"

CASES = [
    ("stickhub", REPO / "validation" / "boards" / "stickhub" / "StickHub.kicad_pcb",
     ["/U1D+", "/U1D-", "GND"]),
    ("jetson-orin", TB / "jetson-orin-baseboard" / "jetson-orin-baseboard.kicad_pcb",
     ["CSI0_CLK_P", "CSI0_CLK_N"]),
    ("hackrf-one", TB / "hackrf" / "hardware" / "hackrf-one" / "hackrf-one.kicad_pcb",
     ["/baseband/IA+", "/baseband/IA-"]),
    ("castor-pollux", TB / "Castor_and_Pollux" / "hardware" / "mainboard" / "mainboard.kicad_pcb",
     ["GND"]),
]


def render(geometry, out_png: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab10.colors
    layer_color = {}
    for c in geometry.copper:
        color = layer_color.setdefault(c.layer_name, colors[len(layer_color) % 10])
        for p in c.polygons:
            xy = [(x / 1e6, y / 1e6) for x, y in p.outline]
            ax.add_patch(MplPoly(xy, closed=True, facecolor=color, edgecolor="k",
                                 linewidth=0.2, alpha=0.55))
            for h in p.holes:
                hxy = [(x / 1e6, y / 1e6) for x, y in h]
                ax.add_patch(MplPoly(hxy, closed=True, facecolor="white",
                                     edgecolor="none", alpha=1.0))
    for v in geometry.vias:
        ax.plot(v.x_nm / 1e6, v.y_nm / 1e6, "o", ms=2.5, color="crimson")
    for p in geometry.ports:
        ax.plot(p.x_nm / 1e6, p.y_nm / 1e6, "s", ms=6, mfc="none", mec="blue")
        ax.annotate(p.name, (p.x_nm / 1e6, p.y_nm / 1e6), fontsize=7, color="blue")
    handles = [plt.Line2D([], [], marker="s", ls="", color=c, label=l)
               for l, c in layer_color.items()]
    ax.legend(handles=handles, fontsize=7, loc="upper right")
    ax.set_title(title)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.invert_yaxis()  # KiCad y grows downward
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> int:
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board

    REPORTS.mkdir(parents=True, exist_ok=True)
    report = {
        "report": "p03_extract",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "boards": {},
    }
    for name, path, nets in CASES:
        if not path.exists():
            report["boards"][name] = {"status": "SKIPPED: board not fetched"}
            continue
        with headless_board(path) as (kicad, board):
            geometry, rep = extract_geometry(board, nets, board_path=str(path))
        n_polys = sum(len(c.polygons) for c in geometry.copper)
        n_holes = sum(len(p.holes) for c in geometry.copper for p in c.polygons)
        entry = {
            "status": "ok",
            "nets": nets,
            "copper_layers_in_stackup": len(geometry.stackup.copper_layers()),
            "board_thickness_nm": geometry.stackup.board_thickness_nm(),
            "copper_layer_sets": len(geometry.copper),
            "polygons": n_polys,
            "holes": n_holes,
            "vias": len(geometry.vias),
            "ports": len(geometry.ports),
            "extraction_counts": rep.counts,
            "stackup_source": rep.stackup_source,
            "assumed_fields": rep.assumed_fields,
            "warnings": rep.warnings,
        }
        report["boards"][name] = entry
        png = REPORTS / f"p03_extract_{name}.png"
        render(geometry, png, f"{name}: {', '.join(nets)}")
        entry["plot"] = png.name
        print(f"{name}: {n_polys} polys, {len(geometry.vias)} vias, "
              f"{len(geometry.ports)} ports -> {png.name}")

    out = REPORTS / "p03_extract.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
