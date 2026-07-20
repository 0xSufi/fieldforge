# Lab server runbook (binyu@server, 192.168.1.252)

## Disk layout (verified 2026-07-19)

| device | size | mount | state | use for |
|---|---|---|---|---|
| nvme0n1p2 (980 PRO) | 1.8 T | `/` | **97 % full (~60 GB free)** | OS + tool installs (`~/opt`) only |
| sda1 (ST1000DM003) | 916 G | `/data` | 90 % full | (existing data) |
| sdb (ST10000VE000) | **9.1 T** | `/data2` | 52 % — **4.2 T free** | **all FieldForge bulk: solver outputs, field dumps, meshes, CI artifacts** |

`/data2/fieldforge/` is the workspace: `scratch/` (solver runs), `baselines/`
(the P0.8 thread-sweep outputs), `palace-runs/` (P0.6 solve), and
`palace-build-tree` (the 2.9 GB Palace build dir, symlinked from
`~/palace/build` so rebuilds still work). Point any large-grid P1 runs and
HDF5 field dumps here — never at the root NVMe.

**Status 2026-07-19: host is powered off.** WoL attempted (etherwake to
9c:69:d3:29:e5:b7 on the LAN interface, plus broadcast wakeonlan) — no
response; needs a physical power button press. `binyu@spark`
(192.168.1.240) is likewise down (not P0-blocking).

Everything below is scripted and waiting; total ~30 min once the host is up.

## 1. One-time setup

```bash
ssh binyu@192.168.1.252
git clone /path/or/remote fieldforge && cd fieldforge   # or rsync from dev box
sudo apt install build-essential cmake libhdf5-dev libboost-all-dev \
    libcgal-dev libtinyxml-dev xvfb
# KiCad 9 + kicad-python (same as docs/headless-kicad.md)
sudo add-apt-repository ppa:kicad/kicad-9.0-releases && sudo apt install kicad
pip install kicad-python shapely scikit-rf gmsh
# openEMS (same recipe as dev box; QCSXCAD GUI not needed)
git clone --recursive https://github.com/thliebig/openEMS-Project.git
cd openEMS-Project && ./update_openEMS.sh ~/opt/openEMS --python
# Palace (Apache-2.0): spack or cmake build with MPI
git clone https://github.com/awslabs/palace && cmake -B build ... && make -j
```

## 2. P0.8 — the 128-thread openEMS baseline (the number P1 must beat)

```bash
cd fieldforge && ./ci/run_ci.sh all          # full test suite on the server
python3 validation/baseline_server.py --threads 128
git add validation/baselines.json && git commit -m "server 128t baseline"
```

## 3. P0.6 — Palace cross-check solve

```bash
python3 - <<'EOF'
import sys; sys.path.insert(0, "pyff")
from pyff.canonical import LineSpec, microstrip_spec
from pyff.board_sim import BoardPort
from pyff.emit_palace import emit
spec = microstrip_spec(LineSpec(w_mm=2.8, h_mm=1.51, eps_r=4.5, length_mm=30, fmax_hz=6e9))
ports = [BoardPort(1, -15.0, 0.0, "+x", "F.Cu", "B.Cu", 2.8),
         BoardPort(2, 15.0, 0.0, "-x", "F.Cu", "B.Cu", 2.8)]
emit(spec.geometry, ports, "palace_msl", name="msl_gate", fmax_hz=6e9)
EOF
mpirun -n 32 palace palace_msl/msl_gate_palace.json
# then: compare port S-params vs validation/reports/coupon_se_lossless_ff.s2p
# gate: |dS21| < 1 dB to 6 GHz between FEM and FDTD on the shared structure
```

## 4. NVLink note

Do NOT install the NVLink bridge yet — that trigger is P1.3 (multi-GPU halo
exchange). When P1.3 starts: power down, install bridge across both 3090s,
then `nvidia-smi nvlink -s` must show active links; record CRC/replay
counters as the system-level baseline.
