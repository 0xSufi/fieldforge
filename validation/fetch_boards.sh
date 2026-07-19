#!/usr/bin/env bash
# Fetch the public test boards used by tests/test_extract_public_boards.py
# into ../../test-boards (kept outside the repo; each keeps its own license).
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p test-boards && cd test-boards
[ -d jetson-orin-baseboard ] || git clone --depth 1 https://github.com/antmicro/jetson-orin-baseboard
[ -d hackrf ] || git clone --depth 1 https://github.com/greatscottgadgets/hackrf
[ -d Castor_and_Pollux ] || git clone --depth 1 https://github.com/wntrblm/Castor_and_Pollux
echo "test boards ready: $(find . -name '*.kicad_pcb' | wc -l) board files"
