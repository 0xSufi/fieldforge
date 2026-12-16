# SPDX-License-Identifier: GPL-3.0-or-later
"""KiCad API-plugin entrypoint: KiCad launches this with KICAD_API_SOCKET /
KICAD_API_TOKEN set; the app connects back over IPC (OrthoRoute pattern).

Python puts this script's own directory on the import path, so
`fieldforge_gui` resolves without help. The solver packages (`pyff`, `mom`)
must be installed in the interpreter KiCad runs plugins with:

    pip install -e "<fieldforge checkout>[gui,kicad]"
"""
import sys

try:
    import pyff  # noqa: F401
except ImportError:
    sys.stderr.write(
        "FieldForge: the 'pyff' package is not installed in this Python "
        f"({sys.executable}).\nInstall the checkout into it:\n"
        '    pip install -e "<fieldforge checkout>[gui,kicad]"\n')
    raise SystemExit(2)

from fieldforge_gui.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
