# SPDX-License-Identifier: Apache-2.0
"""P0.1 validation report: environment + IPC API capability matrix.

Regenerate with:  python validation/report_env.py
Writes validation/reports/p01_env.json. This report has no plots by design —
it asserts tool presence and API capabilities, not simulation numbers.
"""
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "pyff"))

BOARD = REPO / "validation" / "boards" / "microwave" / "microwave.kicad_pcb"
OUT = REPO / "validation" / "reports" / "p01_env.json"


def tool_version(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001 - report the failure, don't crash the report
        return f"UNAVAILABLE: {e}"


def main() -> int:
    from importlib import metadata

    report = {
        "report": "p01_env",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "node": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "tools": {
            "kicad_cli": tool_version(["kicad-cli", "version"]),
            "xvfb": "present" if shutil.which("Xvfb") else "MISSING",
        },
        "packages": {},
        "ipc_capabilities": {},
    }
    for pkg in ["kicad-python", "shapely", "numpy", "scipy", "matplotlib"]:
        try:
            report["packages"][pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            report["packages"][pkg] = "MISSING"

    from pyff.kicad_session import headless_board

    caps = report["ipc_capabilities"]
    with headless_board(BOARD) as (kicad, board):
        caps["connect_ping"] = "ok"
        caps["kicad_version"] = kicad.get_version().full_version
        caps["copper_layer_count"] = board.get_copper_layer_count()
        caps["nets"] = len(board.get_nets())
        caps["tracks"] = len(board.get_tracks())
        caps["vias"] = len(board.get_vias())
        pads = board.get_pads()
        caps["pads"] = len(pads)
        caps["pad_polygons"] = len(board.get_pad_shapes_as_polygons(pads))
        stackup = board.get_stackup()
        caps["stackup_layers"] = [
            {
                "layer": str(l.layer),
                "name": l.user_name,
                "thickness_nm": l.thickness,
                "material": l.material_name,
                "type": l.type,
            }
            for l in stackup.layers
        ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT}")
    print(json.dumps(report["ipc_capabilities"], indent=1, default=str)[:800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
