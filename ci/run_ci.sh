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
run_mom()    { python3 -m pytest tests/test_mom_mie.py tests/test_mom_mesh.py \
                 tests/test_mom_m31.py tests/test_mom_m32.py \
                 tests/test_mom_bridge.py tests/test_mom_m33.py \
                 tests/test_mom_m34.py tests/test_mom_m35.py \
                 tests/test_mom_m37.py tests/test_mom_m38.py \
                 tests/test_mom_m39.py -q; }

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
    ssh "$WS" "cd ~/fieldforge && FFDTD_BUILD_DIR=\$HOME/fieldforge/core/build LD_LIBRARY_PATH=\$HOME/opt/lib ~/opt/ff-venv/bin/python -m pytest tests/test_cuda_1d.py tests/test_cuda_3d.py tests/test_cuda_cpml.py tests/test_cuda_march.py tests/test_cuda_debye.py tests/test_cuda_sibc.py tests/test_resonator_q.py tests/test_liveview.py tests/test_halo.py tests/test_dual_gpu.py tests/test_dual_board.py tests/test_ffdtd_driver.py -q --deselect tests/test_cuda_march.py::test_march_throughput"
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
    ssh "$HOST" "cd ~/fieldforge/core && cmake -B build -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build -j >/dev/null && cd ~/fieldforge && ~/opt/ff-venv/bin/python -m pytest tests/test_cuda_1d.py tests/test_cuda_3d.py tests/test_cuda_cpml.py tests/test_cuda_march.py tests/test_cuda_debye.py tests/test_cuda_sibc.py tests/test_resonator_q.py tests/test_liveview.py tests/test_halo.py tests/test_dual_gpu.py tests/test_dual_board.py tests/test_ffdtd_driver.py -q && ~/opt/ff-venv/bin/python ci/perf_guard.py"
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
