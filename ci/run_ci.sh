#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# FieldForge CI entry point.
#
#   ./ci/run_ci.sh unit     - fast pure-python tiers (model, mesh, analytic, parser)
#   ./ci/run_ci.sh mom      - CPU-only MoM tier (Mie, RWG mesh, M3.1 EFIE gates)
#   ./ci/run_ci.sh kicad    - + headless KiCad IPC integration tests
#   ./ci/run_ci.sh solver   - + openEMS V0 gates (Z0 within 2% analytic)
#   ./ci/run_ci.sh cuda     - CUDA build + 1D Yee gates (arch of local GPU)
#   ./ci/run_ci.sh gpu-solver - GPU board-solver gates (ports+DFT Z0/S,
#                             ~8 min of solves on the local GPU)
#   ./ci/run_ci.sh all      - everything above
#   ./ci/run_ci.sh server   - dispatch 'all' + 128-thread baseline on binyu@server
#
# Exit code != 0 on any failure. Solver tiers need ~/opt/openEMS.
# pyff and mom resolve from the checkout ('python3 -m pytest' puts the
# repo root on the path); the unit and kicad tiers also test the panel
# (fieldforge_gui, under kicad-plugin/), which needs 'pip install -e .'
# - they stop with that instruction if it is missing. No path hacks.
set -euo pipefail
cd "$(dirname "$0")/.."

TIER="${1:-unit}"

# Tiers select by MARKER (pytest.ini), never by file list: a test file
# with no tier marker is 'unit' by definition, so nothing is orphaned.
UNIT_EXPR="not (mom or kicad or solver or cuda or gpu or multigpu)"
# FDTD kernel tier as run on the lab GPU boxes (adds the 2-GPU gates,
# which skip cleanly on single-GPU nodes)
CUDA_LAB_EXPR="cuda or multigpu"

# pyff and mom resolve from the checkout, but fieldforge_gui lives under
# kicad-plugin/ and is only importable once the project is installed.
need_install() {
  python3 -c "import fieldforge_gui" 2>/dev/null || {
    echo "FATAL: fieldforge is not installed in $(command -v python3)." >&2
    echo "       Run: pip install -e '.[dev]'   (from the repo root)" >&2
    exit 2; }
}

run_unit()   { need_install; python3 -m pytest -m "$UNIT_EXPR" -q; }
run_kicad()  { need_install; python3 -m pytest -m kicad -q; }
run_solver() { python3 -m pytest -m solver -q; }
run_cuda()   { python3 -m pytest -m cuda -q; \
               python3 ci/perf_guard.py; }
run_gpu_solver() { python3 -m pytest -m gpu -q; }
run_mom()    { python3 -m pytest -m mom -q; }

case "$TIER" in
  unit)   run_unit ;;
  mom)    run_mom ;;
  kicad)  run_unit; run_kicad ;;
  solver) run_unit; run_solver ;;
  cuda)   run_cuda ;;
  gpu-solver) run_gpu_solver ;;
  cuda-ws3)
    # canary box: no CUDA toolchain - tests run against a dev-built
    # multi-arch (sm_61+sm_86) libffdtd.so. Since 2026-08-05 the dev
    # box builds it (nvcc 12.0); the rig is no longer in the loop.
    WS=binyu@workstation3
    if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$WS" true 2>/dev/null; then
      echo "FATAL: $WS unreachable (lab access)." >&2; exit 2
    fi
    nice -n 15 cmake --build core/build -j4 >/dev/null
    rsync -aq --exclude .git --exclude "*_work" \
      --exclude core/build-march "$(pwd)" "$WS":~/
    ssh "$WS" "mkdir -p ~/fieldforge/core/build && sync"
    # ws3 heat-soaks under sustained load (clocks collapse ~10 min in);
    # perf-sensitive checks run AFTER a cooldown, per the lab protocol
    ssh "$WS" "cd ~/fieldforge && FFDTD_BUILD_DIR=\$HOME/fieldforge/core/build LD_LIBRARY_PATH=\$HOME/opt/lib ~/opt/ff-venv/bin/python -m pytest -m '$CUDA_LAB_EXPR' -q --deselect tests/test_cuda_march.py::test_march_throughput"
    ssh "$WS" "until [ \$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits) -le 55 ]; do sleep 30; done"
    ssh "$WS" "cd ~/fieldforge && FFDTD_BUILD_DIR=\$HOME/fieldforge/core/build LD_LIBRARY_PATH=\$HOME/opt/lib ~/opt/ff-venv/bin/python -m pytest tests/test_cuda_march.py::test_march_throughput -q && FFDTD_BUILD_DIR=\$HOME/fieldforge/core/build LD_LIBRARY_PATH=\$HOME/opt/lib ~/opt/ff-venv/bin/python ci/perf_guard.py"
    ;;
  mom-ws3)
    # MoM tier with the GPU tests live (cupy in ~/ff-venv on ws3)
    WS=binyu@workstation3
    if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$WS" true 2>/dev/null; then
      echo "FATAL: $WS unreachable (lab access)." >&2; exit 2
    fi
    rsync -aq --exclude .git --exclude "*_work" \
      --exclude core/build-march "$(pwd)" "$WS":~/
    ssh "$WS" "cd ~/fieldforge && PATH=\$HOME/ff-venv/bin:\$PATH ./ci/run_ci.sh mom"
    ;;
  cuda-server)
    HOST=binyu@192.168.1.252
    if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" true 2>/dev/null; then
      echo "FATAL: $HOST unreachable (lab access)." >&2; exit 2
    fi
    rsync -aq --exclude .git --exclude "*_work" --exclude core/build \
      "$(pwd)" "$HOST":~/
    ssh "$HOST" "cd ~/fieldforge/core && cmake -B build -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build -j >/dev/null && cd ~/fieldforge && ~/opt/ff-venv/bin/python -m pytest -m '$CUDA_LAB_EXPR' -q && ~/opt/ff-venv/bin/python ci/perf_guard.py"
    ;;
  all)    run_unit; run_mom; run_kicad; run_solver; run_cuda; run_gpu_solver ;;
  server)
    HOST=binyu@192.168.1.252
    if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" true 2>/dev/null; then
      echo "FATAL: $HOST unreachable (lab access). Power the server on first." >&2
      exit 2
    fi
    ssh "$HOST" "cd ~/fieldforge && git pull -q && ./ci/run_ci.sh all"
    ssh "$HOST" "cd ~/fieldforge && python3 validation/baseline_server.py"
    ;;
  *) echo "unknown tier $TIER" >&2; exit 1 ;;
esac
echo "CI tier '$TIER' PASSED"
