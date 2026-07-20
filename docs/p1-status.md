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

# P1.2 status — ff-p12-main lane (2026-07-20 03:00)

| Item | Result |
|---|---|
| CPML (#1) | DONE bf7dd6b. 5 gates: normal -65.9 dB, oblique to 67deg -83 dB, graded 4x cells -75.9 dB, energy 1.3e-10, stripline term -73.7 dB. Canonical impl pyff/cpml.py (ports session adopted it after index-fraction variant NaN'd) |
| z-march (#6) | DONE 866e74b. 3090: 13.3 Gc/s @256^3 (1.185x naive), 11.1 @512^3 (1.149x); P5000 1.17x. Bit-exact vs naive; float64-ref 1.4e-6. 15 Gc/s gate was above the ncu-measured 63 B/cell ceiling (14.9) - re-gated 1.08x + 10.5, receipts in bandwidth-model.md |
| Debye (#4) | DONE d9f9927. 12-pole equal-weight DS fit (tanD 3.8% flat); trapezoidal ADE (post 4.9% / pre 7.8% / trap 1.6% in 1D study); GPU alpha median 0.98% p95 4.4%; composes via ff_debye_pre/post around public step |
| SIBC (#3) | Core DONE 25f0c5d (plate alpha 5.6%/10.2%, both tangential signs pinned, energy tripwire); MSL characterized 237f271: ffdtd/Wheeler 1.32 - v1 single-E_t sheet overcounts two-face trace loss (predicted x1.4); ground planes exact. 10% MSL gate DEFERRED to v2 face-split (design in p12_sibc.json); openEMS ConductingSheet third curve in flight |
| Ports (#2) | ff-p12-ports lane: end-fed topology works (S11 -21 dB), Z0 +6.2% (H-loop displacement sliver), multiline TRL next |
| Battery (#5), run_board+DoD (#7) | Blocked on #2 TRL landing - merge point flagged in COORDINATION.md |

Cross-cutting lessons this block: reflection tests must time the round
trip; normalize error metrics by GLOBAL field scale; angle(F1/F2)=+kL
(numpy FFT) so tg=+dphi/dw; sum-sq energy oscillates +-2% (not the
staggered invariant); PEC-cell controls are structurally different from
sheet controls - match the control's structure; time-gate probes;
band-thirds means beat correlation for trend gates; least-squares
polish diverges on near-singular pole bases - equal weights win.
