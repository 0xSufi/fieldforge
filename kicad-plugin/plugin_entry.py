# SPDX-License-Identifier: GPL-3.0-or-later
"""KiCad API-plugin entrypoint: KiCad launches this with KICAD_API_SOCKET /
KICAD_API_TOKEN set; the app connects back over IPC (OrthoRoute pattern)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fieldforge_gui.app import main

if __name__ == "__main__":
    raise SystemExit(main())
