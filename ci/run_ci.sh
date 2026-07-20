#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# FieldForge CI entry point.
#
#   ./ci/run_ci.sh unit     - fast pure-python tiers (model, mesh, analytic, parser)
#   ./ci/run_ci.sh kicad    - + headless KiCad IPC integration tests
#   ./ci/run_ci.sh solver   - + openEMS V0 gates (Z0 within 2% analytic)
#   ./ci/run_ci.sh cuda     - CUDA build + 1D Yee gates (arch of local GPU)
#   ./ci/run_ci.sh gpu-solver - GPU board-solver gates (ports+DFT Z0/S,
#                             ~8 min of solves on the local GPU)
#   ./ci/run_ci.sh all      - everything above
#   ./ci/run_ci.sh server   - dispatch 'all' + 128-thread baseline on binyu@server
#
# Exit code != 0 on any failure. Solver tiers need ~/opt/openEMS.
set -euo pipefail
cd "$(dirname "$0")/.."

TIER="${1:-unit}"

run_unit()   { python3 -m pytest tests/test_model.py tests/test_mesh.py \
                 tests/test_analytic.py tests/test_kicad_pcb_parser.py tests/test_debye.py tests/test_ffview.py tests/test_board_sim_mesh.py -q; }
run_kicad()  { python3 -m pytest tests/test_kicad_ipc.py tests/test_extract.py \
                 tests/test_extract_public_boards.py -q; }
run_solver() { python3 -m pytest tests/test_openems_gates.py -q; }
run_cuda()   { python3 -m pytest tests/test_cuda_1d.py tests/test_cuda_3d.py \
                 tests/test_cuda_cpml.py tests/test_cuda_march.py tests/test_cuda_debye.py tests/test_cuda_sibc.py tests/test_resonator_q.py tests/test_liveview.py tests/test_halo.py tests/test_ffdtd_driver.py -q; \
               python3 ci/perf_guard.py; }
run_gpu_solver() { python3 -m pytest tests/test_cuda_ports.py -q; }

case "$TIER" in
  unit)   run_unit ;;
  kicad)  run_unit; run_kicad ;;
  solver) run_unit; run_solver ;;
  cuda)   run_cuda ;;
  gpu-solver) run_gpu_solver ;;
  cuda-server)
    HOST=binyu@192.168.1.252
    if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" true 2>/dev/null; then
      echo "FATAL: $HOST unreachable (lab access)." >&2; exit 2
    fi
    rsync -aq --exclude .git --exclude "*_work" --exclude core/build \
      "$(pwd)" "$HOST":~/
    ssh "$HOST" "cd ~/fieldforge/core && cmake -B build -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build -j >/dev/null && cd ~/fieldforge && ~/opt/ff-venv/bin/python -m pytest tests/test_cuda_1d.py tests/test_cuda_3d.py tests/test_cuda_cpml.py tests/test_cuda_march.py tests/test_cuda_debye.py tests/test_cuda_sibc.py tests/test_resonator_q.py tests/test_liveview.py tests/test_halo.py tests/test_dual_gpu.py tests/test_ffdtd_driver.py -q && ~/opt/ff-venv/bin/python ci/perf_guard.py"
    ;;
  all)    run_unit; run_kicad; run_solver; run_cuda; run_gpu_solver ;;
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
