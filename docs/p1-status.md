# P1.1 status — 2026-07-19

3D CUDA Yee kernel family (ffdtd) on the P0.9 skeleton. **All seven backlog
items shipped in one session; every acceptance gate exceeded.**

| # | Item | Result |
|---|---|---|
| 1 | Server CUDA env | nvcc 12.4 / driver 580, sm_86 build clean, 1D gates 5/5 on 3090 (`p11_env.json`) |
| 2 | 3D uniform Yee kernels | float32 NumPy bit-match, light-speed ToF, **cavity modes ≤0.5 %**, energy conservation |
| 3 | Graded rectilinear grids | pyff.mesh graded cavity ≤0.5 %; **P0 coupon SimSpec grid runs verbatim**, modes ≤0.5 % |
| 4 | Materials v0 | uint8 index + ε/κ tables; dielectric cavity scales 1/√εr ≤0.5 % |
| 5 | Benchmark suite | **RTX 3090: 9.6 Gcells/s @ 512³ (134 M) = 4.4× target, 43.9× CPU baseline**; P5000 2.7 Gc/s; graded (SimSpec pathway) penalty 0.2 % (`p11_bench.*`) |
| 6 | openEMS cross-check | identical graded mesh, PEC cavity: **worst resonance delta 0.0099 %** (gate 0.5 %) (`p11_crosscheck.*`) |
| 7 | CI | cuda tier (18 tests) both arches + best-of-3 perf guard (≤85 % fails; P5000 has ±10 % thermal clock spread, 3090 ~99.6 % repeatable) |

Numbers context: 9.6 Gc/s ≈ 97 B/cell-update effective traffic against the
3090's 936 GB/s — a naive two-kernel scheme at 37 % of the 36 B/cell tuned
ceiling (~26 Gc/s). The z-march fused/tiled kernel remains as headroom for
P1.2+, not needed for any P1.1 gate.

Definition of done: `cmake --build core/build` produces sm_61+sm_86;
`ci/run_ci.sh cuda && ci/run_ci.sh cuda-server` runs all gates + guards on
both machines; the ≥100 M-cell graded benchmark goes through the real
pyff.mesh → grid_tables_from_lines (SimSpec) pathway.

Carry-over into P1.2: CPML absorbing boundaries, SIBC conductor sheets,
ports/DFT → S-parameters, z-march kernel, Debye dispersion. NVLink bridge
install remains parked until P1.3.
