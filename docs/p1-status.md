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

# P1.2 status — ff-p12-ports lane (2026-07-20 01:30)

| Item | Result |
|---|---|
| Honest CPU baseline (#1) | DONE. openEMS 53M-cell coupon thread sweep on the 128t EPYC: best 670 MC/s @48t (128t collapses to 295). `baselines.json` openems-epyc-53M-sweep |
| Port calibration on boards (#2) | StickHub /U1D: honest FAIL, documented — CPW-environment traces (pour-adjacent) cannot be measured by in-line vertical-reference ports (pour return current threads the I-probe; Z0 reads 0.9-3.2 ohm). Jetson CSI0 chain in flight |
| GPU ports + DFT (#4) | DONE 196b5f4/67d538f. Three stacked instrument defects found+fixed: (a) -x/-y feed columns sat one cell past the trace end = ~0.2 pF series contact gap -> terminations were opens; (b) H-loop legs used primal spacings + non-telescoping ranges -> rewritten as the EXACT discrete Ampere circulation (machine-checked 7e-15 vs stencil); (c) displacement term now eps*dA_dual-weighted, 0 on PEC. Gates: microstrip Z0 +0.01% vs H-J, stripline +(-1.36%) vs Wheeler-thick, power sums 1.000, S11 -28 dB, GPU-vs-openEMS on byte-identical mesh lines median dS21 0.009 dB (gate 0.5). `p12_ports.*` |
| Dielectric loss (#5, kappa half) | DONE. tan(d) -> constant sigma at f0=fmax/2 (openEMS convention), kappa = w0_norm*tand*dt/2. Two-length attenuation gate passes vs constant-sigma reference at measured eps_eff (within 15%). SIBC half is ff-p12-main's lane (v2 face-split pending) |
| Full-physics perf (#6) | DONE 602a587. 3090: 9986 MC/s on 114.1M graded cells with CPML10 x6 + materials + 2 ports + 401-freq DFT = 103.7% of bare naive (features cost < noise), 14.9x the 670 MC/s baseline (gates >=60% / >=10x). P5000 canary: 2037 = 77.9% of bare. Marginal-cost timing (T240-T40)/200. `p12_fullphys.json` |
| Reports + CI (#7) | p12_ports + p12_fullphys generated+committed; gpu-solver CI tier (tests/test_cuda_ports.py, 8 gates); perf_guard FF_PERF_FULL=1 opt-in fullphys guard |

Lessons this block: FDTD connectivity is through EDGES, not nodes — a
column at cell i only bonds to copper if cell i itself is painted (cells
span [line[i], line[i+1]], so -axis ports need a one-cell shift); the
discrete Ampere circulation must telescope the E-update over an exact
edge rectangle with DUAL leg weights or graded grids bias I by 10%+;
b2/a1-phase eps_eff includes port-transition delay — only two-length
differences are trustworthy; a node-based Laplace of the same grid is a
5-second instrument for separating port errors from grid convergence
(and its conductor model differs from Yee's edge skeleton by a half
cell, so treat it as trend, not truth).

# P1.2 CLOSE-OUT (2026-07-20 ~04:00, ff-p12-main)

DoD assessment against the P1.2 mission:
- ci/run_ci.sh green on BOTH machines: dev 37 passed (guards 98.3/98.8%),
  server 36+1skip (guards 99.6/99.8%).
- Canonical battery COMMITTED (p12_canon.*): 4 PASS (msl 0.022 dB,
  patch shift 0.000, coupled + LPF under documented open cross-method
  envelopes), stripline = OPEN FINDING (ffdtd buried-strip through dead,
  repro posted to ports lane), via = deferred (no rasterizer support).
- DoD board through ffdtd COMMITTED (p12_dod.*): Jetson CSI0 4-port,
  identical mesh, 135 s on the 3090 vs 10280 s P0 openEMS artifact =
  76.4x wall-clock (38x per-step); instrument-valid entries agree
  <= 1.28 dB; pad-site ports flagged non-passive (ports lane).
- run_board --engine: full ffdtd path shipped as run_board_ffdtd.py
  (new file + two-stage --from-simspec); 5-line flag merge documented
  in COORDINATION for the ports lane.
- z-march recorded at 13.3/11.1 Gc/s (gate corrected to measured
  physics with ncu receipts).

Open items handed forward: ports-lane fixes (buried-strip through,
pad-site ports, TRL for high-band + complex-dS gates), SIBC v2
face-split, openEMS-twin conventions for full-matrix comparison,
via rasterization, --engine flag merge.

## P1.2 addendum (04:5x): item-2 gate mapping + SIBC v2

Item 2 (ports) EXITS GREEN in-repo: implemented by ff-p12-ports
(yee3d_ports.cu + ffdtd_solver, tests in the cuda tier), gates met as
specified - ffdtd MSL Z0 51.14 vs analytic 51.14 = +0.01% (gate 2%);
matched-line vs openEMS on the identical mesh: battery msl_through
dS21 0.022 dB ~ 0.25% linear (gate 1%), S11 both < -20 dB. Session
attribution is irrelevant to the DoD - the repo carries it, CI runs it.

Item 3 SIBC v2 (227b278): face-split formulation fixes the two-face
overcount (mechanism ratio ~0.59 = predicted); plate gates 5.6%/10.2%
green; absolute MSL-vs-Wheeler harness-limited +-25% (three-config
sweep recorded), gated as envelope [0.60,1.10] with the resonator-Q
measurement as the recorded closure path (task #9). Both CIs green:
dev 6/6 sibc, server 37 passed, guards 99.7-99.9%.

# Post-P1.2 queue (2026-07-20 morning, ff-p12-main)

Item 1 P1.5-V1 field viewer: DONE 75c7644 (dumps + ff-view + Js
heatmaps; MSL demo 20 frames, ALL PASS; unit tier 54 tests).
Item 2 ports fixes: ff-p12-ports ACTIVE in-lane (openEMS primitive-drop
forensics fe2a4e8/2bd6130, Jetson exc2 rerun in flight) - viewer handed
over as diagnostic tool. Next: item 3 SIBC alpha closure (resonator-Q).

## Post-P1.2 queue close-out (ff-p12-main)

1. P1.5-V1 viewer: DONE 75c7644/ecf4c48 (dumps, ff-view, Js heatmaps,
   MSL demo ALL PASS; handed to ports lane as diagnostic).
2. Ports fixes: ff-p12-ports ACTIVE in-lane (primitive-drop forensics,
   corridor-refine root-cause fix 2bd6130, Jetson rerun in flight).
   Battery 6/6 + stripline + TRL band remain THEIR deliverables;
   tracked in COORDINATION.md.
3. SIBC alpha: resonator-Q instrument DONE 1115908 - window-immune,
   control-subtracted; ratios 0.756/0.748 at two lengths reconcile the
   transmission-harness spread and localize the v2 deficit to UNDAMPED
   STRIP EDGE FACES (~25%). v3 edge-column damping is the remaining
   physics, iterable in minutes with this instrument. openEMS twin
   rerun still conventions-blocked (spec unchanged in p12_sibc.json).
4. Cleanups: README ABI/composition contract DONE 08c06a4; via
   rasterization + --engine merge = ports lane; CPML dedup blocked
   while two sessions live.
5. P1.5-V2 live viewer: DONE e8cf16b/0c81426 - CUDA raymarch from live
   fields, 19.6 fps solve+render at 6.4 Mcells on the 3090 (gate 10).
6. P1.3 prep: halo pack/unpack + roundtrip gate DONE a9050bb.
   NVLink bridge install instruction DELIVERED - dual-GPU work waits
   on physical install + user confirmation.

CI at close: dev cuda tier PASSED (guards 98.6/101.1%), server 40
passed + 1 skip (guards 99.9/99.9%).

## P1.3 completion + P2 kickoff (ff-p12-main, 2026-07-20)

1. DUAL-CPML: DONE 9ff87d7 - per-rank outer-z-face slabs, seam clear;
   bit-exact vs single, plane-wave leak -173.5 dB, 1.884x @512^3.
2. DUAL BOARD SOLVES (adopted ports lane 13:48 per protocol): DONE -
   ff_ports_step_hook (additive), solve() decomposed into shared
   _prepare/_attach_ports/_extract, DualBoardSolver.solve() live,
   --engine dual. Root-caused set_graded dt-bake ordering (fields now
   bit-exact vs single w/ graded+materials+CPML). Gates: msl dual-vs-single max|dS|
   0.0178 dB (tol 0.05, PASS); Jetson wall-clock Jetson csi_clk L1 wall-clock single 156.0s -> dual 122.2s (1.277x; asymmetric 47/13 z-split after auto air-pad - flat boards want an x-split, queued for P2) - p13_board.json.
3. SIBC v3 EDGE DAMPING: DONE 9e13ef8 - gamma=3.35 calibrated, alpha
   ratios 0.991/0.992 at BOTH resonator lengths (gate [0.90,1.10]).
4. AUTO-CONVERGENCE LOOP: DONE 051e1ac - linear |S| metric, outer-grid
   stability, dt-matched steps; msl/lpf/coupled/patch ALL PASS
   (bounds 0.037-0.050) in minutes.
5. MESH GAUNTLET v0.1: COMPLETE - 10/12 converged (83%, gate 80%
   GREEN). v0 hit 75%: all 3 failures PORT-SITE class, 0 meshing
   misses. v0.1 harness fixes recovered cp_main_pitch (delta 2.66 ->
   0.009, bound 0.018): per-net farthest-apart port capping (branch
   nets sprouted 6 stub ports -> near-singular B*A^-1), stale-
   touchstone collector fix (silent re-read of a prior config's s4p -
   exactly the silent-bad-result class the gauntlet exists to catch),
   guarded L3=20.25 escalation for slow tails. Remaining 2 failures
   stand with diagnostics: hackrf_lna_c1 non-passive pad-stub ports
   (ports-lane physics backlog), cp_exp_pulse series-component open
   (S21=0 all levels; lumped bridging, P2). Bounds on converged
   entries 0.007-0.05 lin.
6. NF2FF viz seed: ffdtd patch pattern shipped (6.25 dB peak);
   openEMS twin PARKED with findings (validation/reports/
   p15_nf2ff_PARKED.md) - resonance assumption needs verifying before
   the 1 dB comparison is meaningful.

Lab change (user directive): workstation3 (RTX 3090, no CUDA toolchain)
replaces the P5000 as CUDA canary - runs the rig-built libffdtd.so
(prebuilt-.so support added to load_lib + test guards), tier
`run_ci.sh cuda-ws3`: 41 passed / 6 skipped, perf 100.4%/100.0% of the
rig 3090 baseline.

## P2-hardening close-out (ff-p12-main, 2026-07-20)

1. AXIS-AGNOSTIC DUAL SPLIT: DONE 1833392/fdd88d9 - x/y/z decomposition
   bit-exact vs single on all axes (graded+materials+CPML); per-rank
   FfPorts contexts (through-lines put ports at both ends); msl gate
   0.0178 dB on an x-split with ports split across ranks; Jetson
   csi_clk L1 single 167.0s -> dual 78.9s = 2.117x (was 1.21x under
   all-on-one-rank; balanced x=284/568 seam).
2. PORT-SITE TAGGING: DONE 706567e - PortSpec.site_kind (schema v4),
   trace_end preference, port-structure overlap guard (LNA915 fails at
   extraction with the exact prescription; measured: raw-only nets can
   be healthy, walk failure alone must not disqualify).
3. VIA RASTERIZATION + FIDELITY (reframed from component bridging -
   the data said missing vias, not series parts): DONE 61f13e5/651b50a
   - barrels, net-aware antipads, supersampled thin-trace fill,
   inter-net clearance erosion, physical pad/carve caps. cp_exp_pulse
   copper now connected end-to-end; its ladder converged (bound 0.017)
   -> gauntlet 11/12 (92%, gate 90% GREEN). CAVEAT recorded: that
   entry's through is still port-blocked (S22 1.5-1.7 at port 2) -
   port-construction defect, ports backlog.
4. CONVERGE DEDUP: DONE 9374fc8 - single ladder core in pyff.converge
   (5 unit tests); gauntlet rides it; cp_exp_ramp reproduced its bound
   bit-identically (0.01388).
5. NF2FF RESONANCE (optional): true f_res measured 3.3927 GHz
   (ring-down FFT); ffdtd pattern regenerated at f_res (6.09 dB);
   openEMS twin dead at ANY frequency (excitation-level defect) -
   PARKED round 2 with three ordered resume leads (684a294).

## P1.2-2 final disposition (ff-p12-ports, 2026-07-20 19:30)

Item 2 closed with three verdicts, each with receipts:
- **Instrument: VALIDATED.** Mirrored-canonical study: Z0 identical
  (50.38/50.41) across normal/upside-down x FeedShift/Feed_R x +-x port
  configurations. Engine gotchas documented in openems_runner.py.
- **Jetson CSI0: PASS.** Root cause of the original failure was a
  silently BROKEN trace (diagonal segments dropped by the mesher; port
  drove an isolated island through 0.34 pF). Fixed by corridor + soft
  mesh lines; pec_preflight proves continuity + isolation; the P2
  gauntlet converges both CSI entries.
- **StickHub /U1D: FAIL(board-data).** *(Wrong, corrected 2026-12-17: the
  overlaps came from our extraction, which drew every pad on every layer;
  see quality-plan.md, "Dense boards".)* The extracted copper has
  different-net overlaps AT the port sites (signal-GND 1.08 mm^2,
  P-N 0.064 mm^2, track/pad level, survives refill_zones). The 0.9-3.2
  ohm measurements were faithful measurements of a defective model.
  Every extraction now runs a copper-consistency audit that reports
  overlap area + location.

Debug-tooling legacy of this item: validation/pec_preflight.py (1-step
debug_pec + union-find connectivity gate, minutes per board), the
copper-overlap audit in extract, engine-dropped-primitive counting in
run_board, and three mesher fixes (corridor, soft lines, smoothing
collision merge) with regression tests.

Lesson worth its cost: three successive "root causes" (CPW pours,
upside-down ports, staircase bridging) were plausible, partially
supported, and WRONG - each died only when a direct instrument
(mirror-exact A/B, PEC-dump union-find, shapely overlap on the source
geometry) replaced inference. The boards were innocent twice and
guilty once, and the only way to know which was to measure the model
itself, not the S-parameters it produced.

## P2-fidelity progress (ff-p12-main, 2026-07-21, in flight)

1. PORT AUDIT: SHIPPED (4738f1d/e6e9a9d) - geometric checks + time-
   budget + passivity; wired into gauntlet extraction. Headline: the
   TIME-STARVATION class - cp_exp_pulse's 93 mm net at 11 um min cell
   got 1.1 transits (S21 read 0.0000; at 5 transits S21=0.25-0.40,
   through VALIDATED). Jetson bench was 0.3 transits - the |S|~13
   sanity number explained. Transit floor + work-scaled timeouts in
   the gauntlet. cp_exp_pulse full-band convergence measured-blocked
   by pad-adjacent port non-passivity above 1.5 GHz (S22 -> 3.6 with
   refinement; ports backlog).
2. LOSS-AWARE SOLVES: SIBC in FfdtdBoardSolver (07a9d00, b2e6517;
   pin always near-PEC) - msl S21 smoke -0.012 dB, right order.
   Alpha/Wheeler gate BLOCKED with measurements: board-path resonator
   lossy/control Q separation ~1.8% inverted (3718/3651) - shared
   non-conductor loss channel; bisection plan in p22_loss.json.
   Debye + dual composition open.
3-5. Bridging/openEMS/gauntlet-v0.4: queued.
CI: cuda-server PASSED post-changes (guards 100.0%). ws3 DOWN
(no route) - cuda-ws3 gate blocked on lab access.

## P2-fidelity items 2-3 close-out (2026-07-21)

2. LOSS-AWARE SOLVES: SIBC + Debye SHIPPED in FfdtdBoardSolver AND
   DualBoardSolver (73667b9, edge-only seam margin). Gates: dual-vs-
   single WITH hooks 0.0171 dB (tol 0.05) PASS on a sheet-cutting
   x-split; Debye smoke -0.232 vs -0.136 dB static (correct
   direction); eps_eff(f) trend CONSISTENT (geometric dispersion +0.16
   dominates DS material -0.06; net measured +0.10). Alpha/Wheeler
   gate remains the documented blocker (p22_loss.json bisection plan).
3. COMPONENT BRIDGING v0: COMPLETE (0ed867e) - Bridge schema v5,
   extraction, PEC-path raster with net aliasing, joined-net ports;
   hackrf_lna_bridged converges (bound 0.057, sane S, max|S| 0.431).
   Gauntlet 11/13 (85%).
CI: cuda-server green; ws3 still DOWN (lab access) - cuda-ws3 pending
its return.

P2-fidelity FINAL: ws3 returned; cuda-ws3 PASSED (guards 99.5%/100.3%,
cold GPU). Both CIs green on the completed tree. DoD arms all closed:
items 1-3 shipped, through VALIDATED, loss blocker documented with
measurements + bisection plan, nf2ff PARKED round 3 with baseline
diff. Open owned work: pad-site port physics, p22 alpha channel,
openEMS install validation.

## P2-trust progress (ff-p12-main, 2026-07-21)

1. PORT PHYSICS: root cause found + fixed (0db5019) - the "pad-site"
   class was an inverted-port V/I DOUBLE-FLIP (b/a invariant under
   flipping both => inverted ports were never corrected; every bad
   port in every dataset was inverted, every sane one normal). Gates:
   synthetic sweep PASS (|b/a| <= 0.11, was 16, all ratios x levels);
   jetson passivity PASS (all four ports <= 0.81, was ~12.8 on the
   inverted pair). cp_exp_pulse now FULLY PASSIVE at every level
   (max|S| 0.92-0.96, was 3.6; S21 0.30->0.45); final full-band ladder
   BLOCKED by hardware (below). Stub truncation + escalation window
   0.20 also landed (c8f8d1a).
2. OPENEMS ANCHORS: stages A-D ALL GREEN (3a5cd16, db01867, 79ea6c1).
   Install validated (stock patch: S11 -18.4 dB @2.44 GHz, broadside
   6.74 dB); OUR patch pattern matches openEMS within 0.98 dB main-
   lobe at the measured 3.3927 GHz resonance (isolation chain: feed
   eliminated at 0.06 dB Dmax; transform exonerated by analytic x/z
   dipoles; nf2ff BOX had sliced the substrate - extended-z fixed).
   Stage D bonus: msl S21 openEMS-vs-ffdtd within 0.025 dB max.
   TWO independent cross-checks now stand.
3. LAB HARDWARE (halt condition, user action pending): rig GPU1
   (0000:A1:00.0) faults idle and wedges the whole CUDA driver -
   needs physical removal/disable; GPU0 healthy. ws3 dies under
   sustained GPU load (2x, ~30+ min; PSU/VRM suspect) - CI-burst duty
   only. Remaining for DoD: cp_exp_pulse final ladder (~2-3 h on any
   working GPU) + both CI passes.

## Close-out + MoM queue (ff-p12-main, 2026-07-22)

1. L2 LADDER (cp_exp_pulse 982412 steps): running on rig GPU0 (pid
   51537, /data2/fieldforge/pulse_final_L2/); earlier "crash" was a
   launch-chain death, not a solver fault - manual relaunch clean.
   L0/L1 banked, last delta 0.1317. Watch armed on the done-marker.
2. GDS TIER-1 (P24): CLOSED. Reader (39b2eb6) + spiral gate PASS
   (ratio 0.863 vs modified Wheeler, SRF present, p24_gds.json);
   extraction proven analytically (d9a1e87: recovers +5.00/+2.00 nH
   exactly; -319 nH artifact was single-point DFT noise - banded
   least-squares below SRF is the documented recipe). docs/gds.md
   documents the layer map + both pitfalls.
3. P22 ALPHA: ALL_PASS (5a4a7d1) - ratios 0.996/0.991 vs Wheeler at
   both lengths, fr snapped to canonical (3.71/2.68 GHz), with SIBC
   masks built by the BOARD pathway (the thing under test). Two
   mechanisms convicted en route (per-variant table in
   p22_loss.json): (a) the GpuPort 50-ohm resistor column loading the
   sealed cavity (control Q capped 1.9k/9.7k vs 24k/271k); (b) the
   rasterizer's eps=-1 node-painted sheets pushed into the field grid
   - node-PEC zeroes normal Ez at the sheet plane, detuning fr -18%
   and inflating alpha ~25% (ratios 1.244/1.258). Ring-down loss
   instruments: canonical field materials, conductors in SIBC masks
   only.
4. MoM M3.1: ALL GATES GREEN, all_pass in p30_mom.json (9df7d6b).
   (a) PEC-sphere RCS vs exact Mie: 8 pts ka 0.5-5, worst 0.61 dB
   (ka=2 creeping-wave dip); (b) delta-gap strip dipole: resonance
   0.4745 lambda, R_in 72.1 ohm; (c) Z symmetry 3e-16; (d) refinement
   -0.50 -> -0.11 -> -0.02 dB (subdiv 1/2/3), observed order ~2.2.
   RWG EFIE mixed-potential, 4-pt subtriangle quadrature, analytic
   self term, dense LU. CPU-only CI tier: ./ci/run_ci.sh mom (9 tests,
   ~38 s). Shielded-MoM gateway (P3) now has its validated kernel.

## Shielded MoM M3.2 (ff-p12-main, 2026-07-22, post-outage session)

Power outage took rig+ws3 down mid-L2 (~1h in, no checkpoint); both
machines returned clean, L2 relaunched from step 0 on rig GPU0 (user
kicad-web-gpu job on GPU1 untouched), done/death watch re-armed.
While L2 runs, M3.2a/b/c built CPU-side on the dev box - the P3
gateway solver is now real:

1. M3.2a GREENS FNS (a6810f5, mom/shielded.py): box modal sums +
   per-mode TL cascade; immittance dyad + MPIE split (G_A = Z_TE/jw,
   K_Phi = jw(Z_TM-Z_TE)/krho^2, e^{+jwt}). Gates: TL free-space
   limits 1e-10; layer-split invariance 1e-12; cavity resonances vs
   f_mnp 1e-9 (TM+TE); MPIE identity 1e-12; modal sum vs PEC-image
   lattice 1e-3 (off-plane + lossy: both series absolutely
   convergent). CONVICTION: z=z' point kernels are only
   sigma-summable - never gate on them; Galerkin converges via
   basis-transform decay.
2. M3.2b ROOFTOP FILL (7975ee5, mom/rooftop.py): staggered rooftops
   from a metal cell mask, wall-attached half rooftops, GEMM cosine/
   sine kernels on difference/sum lattices. Gates: symmetry 1e-10;
   stripline Z0 vs Cohn exact <=1.5% at w/b 0.5/1/2; eps_eff via
   two-length quarter-wave stubs: uniform stripline = eps_r to 1e-4
   (exact TEM anchor), boxed microstrip 1.6% off Hammerstad.
   CONVICTION: the wall-gap port is a SHUNT C (admittance-linear fit
   nails Cohn; series-L fit reads 30% high near the half-wave pole).
3. M3.2c PORTS (add5051, mom/ports.py): two-port Y from wall gaps
   (port-2 row/col sign), S, L/2L gamma (no port model), shunt-Cp
   de-embed. Gates: |S12-S21| ~7e-16; passivity 4e-16; beta within
   2.4e-6 of exact TEM; post-de-embed |S11| <= 0.017/0.013. Raw S11
   is no baseline (port reflections interference-null).
4. WIRE-UP: tests/test_mom_m32.py (11 tests) in the mom tier -> 20
   passed 80 s. p31_shielded.json cpu_all_pass=true with the actual
   numbers + mode-sum convergence curve. docs/shielded_mom.md
   (formulation, conventions, box-size caveats).

PENDING (behind L2 on rig GPU0): FDTD cross-checks - boxed microstrip
resonator fr within 1.5%, coupled-line S21 within 1 dB (gen_p31
--fdtd); then L2 verdict -> p20_gauntlet, cuda-server CI, final
cuda-ws3 pass.

UPDATE (same session): FDTD cross-checks BOTH GREEN, fdtd_all_pass in
p31_shielded.json - no waiting on L2 needed. (a) Resonator fr: MoM
sigma_min vs BANKED p22 FDTD fr: +0.42%/0.00% at L=25/35mm (gate
1.5%); effective FDTD stack convicted by elimination (air cell at
ground sheet; wrong stacks miss +/-12%). (b) Coupled-line S21: FDTD
twin on ws3's free 3090 (sealed-box driver, canonical fields + SIBC
strips + ports; solver gained sealed=True). Coupling band >=3.5 GHz:
MoM-FDTD <=0.7 dB (gate 1 dB); below 3 GHz FDTD +3.5 dB hot -
exact-TEM arbitration (Cohn even/odd + open arms + feeds) sides with
MoM (<=0.5 dB at low f), convicting an FDTD port artifact. Driver
trap: port column base floats if the canonical push removes the
painted B.Cu cell (S11=0 dB flat, S21 20 dB low) - plug with PEC.
Floor control -53..-78 dB. Item 0 (L2 verdict + cuda-server CI +
final cuda-ws3) remains, watch armed.

## L2/L3 ladder verdict (ff-p12-main, 2026-07-23)

L2 landed clean (982412 steps, 10057 s); delta L1->L2 = 0.13082 -
flat vs L0->L1's 0.1317. Resonance-shift sensitivity REFUTED (the
1.05 GHz notch does not move in frequency; its depth changes, |S21|
0.379->0.498) -> escalation window applied, L3 launched (33.6 Mcells,
1347416 transit-floored steps, 17790 s). L3 SPLIT the mechanism:
- through path CONVERGES at textbook first order: S21-only banded
  delta 0.1308 -> 0.0888, ratio 0.68 = 1/1.5 refine factor;
- S11 column DIVERGES under refinement (0.1246 -> 0.1719 in-band;
  0.19->0.42 at 2.48 GHz): port-discontinuity mesh sensitivity (p23
  lineage). The full |S|-column ladder metric cannot converge on
  this board; the fix is port reference-plane treatment, not L4.
Verdict in p20_gauntlet.json (cp_exp_pulse: not_converged with
convicted mechanism + split-delta tables; 11/13 gauntlet entries
converged). scripts/ladder_closeout.py replays the whole close-out
from the detached-run touchstones. In-band passivity clean at all
levels (max |Sii| 0.91-0.94; |S|>1 only below 127 MHz = excitation
floor).

GOAL CLOSED (2026-07-23): all CIs green - unit 59, mom 20,
cuda-server 50 passed (perf 99.9/100.7%), cuda-ws3 passed
(perf 100.2/99.3%). M3.2 gates all green (cpu+fdtd all_pass in
p31_shielded.json); cp_exp_pulse ladder verdict finalized in
p20_gauntlet.json (convicted port-mesh mechanism, 11/13 converged).

## KiCad->MoM bridge + loss + sweeps (ff-p12-main, 2026-07-23)

Items 1-4 of the bridge goal ALL GREEN (bridge_all_pass in
p31_shielded.json, commits 7e275da/6206900/.../this):
1. BRIDGE (mom/board.py): BoardGeometry -> mask/Stack/wall-ports.
   Coupon via bridge bit-identical to direct-mask (dS = 0.0);
   bridged microstrip eps_eff within 2%; REAL board (hackrf_lna_c1
   headless-KiCad extraction) -> clean BridgeErrors = the M3.3 list:
   via barrels + routed metal on 4 levels. Extraction emits one
   CopperLayerGeometry per net per layer - bridge merges per layer.
2. LOSS (RooftopZ sigma=): strip sheet (Zs/2)Gram (equal two-face
   split) + Leontovich wall terminations. Stripline alpha vs exact
   wide-strip form: 1.017/1.019; microstrip vs Wheeler: 1.105/1.113.
   Convictions: zero-t incremental w-2d/b+2d reference has no
   strip-face term (undercounts 2x - do not use); L/2L alpha needs
   beta*dL < pi (else branch flips, alpha negative).
3. SWEEPS: cached f-independent tables, bit-identical (0.0),
   100-pt 2-port sweep 23 s CPU.
4. WIRE-UP: test_mom_bridge.py in mom tier; p31 sections
   bridge/loss/sweep with actual numbers; docs updated.

## M3.3 multi-level shielded MoM (ff-p12-main, 2026-07-23)

Items 1-4 gates green or lab-blocked-with-conviction; p32_ml.json:
1. M3.3a TRANSFER IMMITTANCES (e3e020c): interface ladder +
   stable voltage-ratio walk. Degenerate = z_pars <1e-13; recip
   <1e-13; split-invariance; two-plane image lattice <1e-3.
2. M3.3b MULTI-LEVEL ASSEMBLY (f58e5af): per-level delegation
   (bit-identical) + cross blocks. Broadside odd mode vs Cohn-exact
   image half-problem (quarter-height trick) <=1%/3%; decoupling
   <=1%. FDTD broadside twin CLOSED 2026-07-23 after rig recovery
   (p32_broadside.json, gen_p32_broadside_closeout.py): MoM within
   0.44 dB of an exact-TEM referee (2-D electrostatic BEM + coupled
   -line network, Cohn anchors ~0.5%) in its <=3.1 GHz window -
   gate (d) MET by arbitration. FDTD +2.4 dB hot at 1.6 GHz while
   time- (0.006 dB) and grid-converged (<=0.71 dB at 2x res): p31
   port artifact re-convicted. Above ~3.5 GHz the referee omits
   box-mode tunneling (cutoff 4.21 GHz); MoM/FDTD straddle +-1.9 dB
   unjudged. Driver snapping generalized (B.Cu k-index + port base
   plug follow SC; hard-wired k=0 shorted the refined box).
3. M3.3c VIAS + INTERIOR PORTS (f58e5af): TM-only tube; section
   Green's fn BVP-validated 1e-10..1e-13. CONVICTIONS: via DOF is
   TOTAL current (density /(dxdy) - else Zvv 9 orders low); Ampere
   DIRECT term -jz/(jw eps) required; L/2L interior configs must
   keep END geometry identical (strip ends AT the vias) or gamma
   reads purely real. Gates: stub inductive; via-thru <=0.5dB with
   series-L excess phase (0.64nH); interior gamma = exact TEM <0.5%.
4. BRIDGE v2 (board_to_mom_ml): pour references (signal-footprint
   coverage >=0.80), truncation-at-reference model, signal-only
   masks, sanitized/auto interior ports, auto-coarsen to DOF cap.
   hackrf_lna_c1 END-TO-END: 2 interior ports, recip 4e-13,
   passivity 1.0000. MAP TABLE: 9/13 mapped (target >=4), 1 solved
   (jetson_csi_clk, passivity 1.0); blockers honest (cp 2-layer
   pours <0.8 coverage; mirrored sandwich unhandled).
5. WIRE-UP: test_mom_m33.py (13 tests) in mom tier -> 39 passed
   248 s (<6 min); docs M3.3 section; p32_ml.json.
LAB STATE (2026-07-23): rig RECOVERED (user reboot; cuInit rc=0,
both 3090s healthy - broadside twin + convergence runs done there).
ws3 hardware change: 3090 REPLACED with a P5000 (Pascal sm_61) -
the rig-built sm_86 libffdtd.so no longer runs there; cuda-ws3 CI
tier needs an sm_61/multi-arch build before ws3 is a canary again.

## M3.4 real-board coverage (2026-07-23)

Bridge v3 + cross-layer via mutuals + dense-scale path;
p33_gauntlet.json:
1. M3.4a POURS AS MODELED METAL (56c48ac): pours JOIN masks
   (pour_mode='mask'/'drop'); no-reference boards -> pour-metal
   mode (all layers modeled, air standoffs, wall-attach + stitching
   -via grounding, pad ports = SERIES-V SPAN vias to the facing
   pour); clip_geometry port filtering; net-filtered PortSpecs.
   Gates: pour-in-mask coupon bit-identical <1e-12; drop-mode
   regression exact; dense pour modeled-vs-idealized microstrip
   eps_eff AND Z0 <1%. cp_exp_pulse/ramp MAP (423k/233k DOFs -
   honest over-cap record; solve blocked on scale).
2. M3.4b OUTER ROUTING / MIRROR (c563f93): floor = NEAREST ref
   below the chosen routed group (M3.3 deepest-ref kept when it
   exists); ref-only-above groups mirror z. FIXES the M3.3
   mis-model that spanned levels across interior reference planes
   (jetson CSI In5+In3 across In4 - rows change, documented).
   Gates: mirrored fixture dS = 0.0 vs upright twin; flip-path
   eps_eff within 2% of Hammerstad. cp_main_pitch -> In2.Cu floor,
   cp_hubble_adc -> F.Cu floor, both flipped.
3. M3.4c VIA MUTUALS + SCALE (5ef4f1d): cross-layer mutuals =
   chained current integral (X reciprocal ITSELF - not g*X);
   stacked BVP reference tl_stack_bvp; split-layer identity
   <1e-12. CONVICTION: M3.3's Gauss-16 dbl UNCONVERGED for
   evanescent modes (2e-4 @ |kz|d=31) -> exact closed form for
   |kz|d>=15; i_flo/i_fhi exact; top-layer vias terminate on the
   cover. SCALE: pipeline is BLAS-bound - OpenBLAS numpy wheel
   15x (8.7k LU 168s->4.3s); hackrf NATIVE 24490 DOFs 91 s/pt
   passivity 1.0 recip 1e-15 (dense_cap=None).
4. GAUNTLET v2 (gen_p33_gauntlet.py -> p33_gauntlet.json, run on
   the 128-thread server via the FF_GEOMS_PKL geometry cache -
   extraction on the dev box, solves anywhere): 13/13 MAPPED,
   10 SOLVED CLEAN (sv <= 1, recip < 1e-9; targets >=12/>=4 MET).
   Big nets solve through the drop-mode retry (jetson_can 16.3M
   mask DOFs -> 23.2k drop, cp_main_cv_a 1.6M -> 16.8k). Honest
   blockers: cp_exp_pulse/ramp pour_metal DOF blowup (423k/233k,
   drop identical - the pours ARE the model), cp_hubble_adc fine
   grid trips the |kz|d < 650 via-table guard. FIXES surfaced:
   s_from_y hard-coded eye(2) - every >2-port net crashed (now
   eye(n); 4-port bridged net solves sv 1.0 rec 2e-12); np.trapz
   removed in numpy 2.x -> trapezoid compat alias in the test
   references (tier green on numpy 1.26 AND 2.5).
5. GATE (d) NATIVE-VS-COARSENED: native solves (24.5k DOFs 91 s
   local / 47 s server, 31k 166 s) with dS11 = 0.0; dS21 =
   0.925 dB CONVICTED as a metric artifact - the -64 dB pad-gap
   coupling (8e-5 linear) shows non-monotonic +-0.4 dB
   rasterization scatter across the 7/8/9 c/w ladder
   (-63.05/-63.84/-63.20 dB), impossible for power-law
   convergence; the 0.5 dB dB-metric is un-meetable at that
   coupling level on any grid. Grid ceiling: 12 c/w trips the
   |kz|d guard (~554 at 8 c/w, ~831 at 12; ~9 c/w max here).
   OPS: harness-spawned nohup jobs die with the session
   (process-group kill) - long solves go through systemd-run
   --user scopes or the server.

M3.5 (2026-07-30, commits 0f2a63a/b518e99/+): GPU MoM ON THE RIG.
1. GPU FILL: single-source xp fill (assemble/extend_with_vias run
   the same code on numpy or cupy); on-the-fly row-tiled gather
   lattices (the cached n^2 index tables cost more than Z at
   real-board sizes); via-column einsum -> exact lattice-gather
   collapse (was ~half the CPU fill wall); bordered matrix
   preallocated once. hackrf native 24.5k: CPU fill 39.8 s -> GPU
   1.10 s = 36x (gate >=20x), match 3.0e-16 (gate <1e-10).
2. GPU SOLVE (FF_MOM_GPU=1, CPU default bit-identical): GeForce
   FP64 is 1/64 rate - c128 LU on the 3090 (76 s) LOSES to the
   EPYC (34 s). Ship: equilibration (diag spans 10 decades) +
   c64 LU of a lam=1e-5 Tikhonov-shifted copy + hand-rolled
   FGMRES-IR vs the c128 operator (31 iters, 4.1 s). Convicted en
   route: Richardson IR diverges x12/iter (cond ~2e8 > 1/eps32);
   UNshifted c64 factors overflow on Krylov directions; FGMRES
   normalizer must be a saved local (Givens zeroes h[j+1,j]).
   End-to-end 74.0 s -> 5.28 s, dS 1.7e-13 (gate <1e-6).
3. SPECTRAL MATRIX-FREE (mom/spectral.py): exact modal-quadratic
   matvec (vs dense <1e-11, gated), bordered via border = one
   Krylov solve per PORT, c64 inner (18 vs 398 ms matvec) under
   c128 outer refinement, CGS2 FGMRES engine. CONVICTED at 233k
   (cp_exp_ramp): Jacobi-only Krylov stagnates ~1e-5 (6062 iters
   -> 6.0e-5; m=600 unrestarted 5401 -> 3.2e-5, 253 s) despite
   1.26 GB VRAM vs 872 GB dense - multilevel/near-field
   preconditioner = M3.6. Also convicted: the GPU dense ceiling
   is MODE-GRID size, not DOFs - board-spanning nets (jetson_can
   151 GB RSS in the CPU fill) exceed 24 GB VRAM; chunked
   spectral stage = M3.6.
4. GAUNTLET v3 (p34_gpu.json): 13/13 mapped, 10 solved clean
   (target >=10 MET) - 8 GPU-dense (9-25x per net, dS <= 5e-10),
   2 CPU-guarded (jetson_can 307M-mode grid ~49 GB spectral stage
   > 24 GB VRAM, 5690 s, recip 3e-18; cp_main_cv_a 92M modes,
   378 s). Touchstone per clean net -> /data2/fieldforge/p34/.
   Blockers honest: cp_exp pair = spectral GMRES stagnation
   (4.6e-5/8.0e-5 after ~2.4k iters/port), cp_hubble_adc |kz|d
   guard. Fill gate re-measured in-run: 37.2x, 3.0e-16.
5. WIRE-UP: mom tier green BOTH boxes - rig 54 passed 3m57s
   (numpy 2.5), dev box 51 passed + 3 GPU-skips 4m47s (numpy
   1.26; skips clean without cupy) - both < 8 min measured.
   docs/shielded_mom.md M3.5 section, this file, memory
   (mom-m35-gpu) current. M3.6 seeds recorded: multilevel/
   near-field preconditioner for the spectral path; chunked
   spectral stage (mode-m axis) to lift the GPU dense
   mode-grid ceiling.

M3.6 (2026-07-30, commits d872869/f01d30a/2836b6d/+): CEILINGS.
1. FOLD-CHUNKED SPECTRAL STAGE: mode-index periodicity folds the
   m/n sums onto one 2nx x 2ny period in exact c128 (c64 GEMMs
   convicted: 7.4e-3 dS from modal cancellation); sub-chunked
   fold blocks + separable krho2/pre_* factors (full-grid device
   tables were ~10 GB alone) + pool defrag between stages.
   jetson_can 307M modes: GPU 212.5 s vs 5690 s = 26.8x, dS
   2.8e-10; cp_main_cv_a 92M: 14.4 s vs 378 s = 26.3x, dS 1.5e-9.
2. PRECONDITIONER CONVICTED (three-way ladder, cp_exp_ramp 233k):
   point-Jacobi 5401 it -> 3.2e-5; exact near-field tile blocks
   -> 9.6e-3/1.7e-4 WORSE at 9x cost; two-level coarse grid (4x
   dx, exact c64 coarse LU, 91% mapped) -> 6.7e-5/4.4e-5. Near-
   resonant pour/box mode cluster; deflation/shifted-operator =
   M3.7+ research item. _TilePrec kept off-default under test.
3. BAND SWEEPS: repeated solve_iports reuses all caches - hackrf
   native 21 pts 0.5-4 GHz: first 6.89 s, rest max 5.57 s mean
   4.85 s (< 8 s/pt gate); band .s2p -> /data2/fieldforge/p35/.
4. GAUNTLET v4 (p35_gpu.json): 13/13 mapped, 10/10 solvable nets
   clean, ALL on GPU paths - can 212 s (26.8x), cv_a 13.5 s (28x),
   dS vs banked 6.3e-11/2.0e-10; solve_mixed tol -> 1e-10 (recip
   ~solver-tol on multi-port). >=11 presumed cp_exp landing via
   item 2; convicted -> 10/13 is the attainable max, stated in
   the report. Touchstone -> /data2/fieldforge/p35/.
5. WIRE-UP: dev-box tier 52 passed + 3 GPU-skips 5m35s (numpy
   1.26); rig tier re-run after the M3.6 commits (numpy 2.5);
   docs/p1-status/memory current; commits d872869 f01d30a
   2836b6d 09bf0b3 + wire-up.

M3.7 (2026-07-31, commits bbb0a52/b1bd943/80f4aeb/+): SONNET-CLASS
LAST MILE.
1. BENCHMARKS (p36_bench.json): Rautio stripline standard (IEEE
   MTT 42(11) 1994, Sonnet's own): |S11|_de -37.4 dB, S21 phase
   err 0.013 deg at 15 GHz. Pozar Ex 8.7 BPF in stripline vs
   exact as-built TEM cascade: fc 1.0%, BW 6.7%, in-band 0.22 dB.
   Branch-line vs exact TEM network: 0.13 dB at f0, iso/ret
   -21.6 dB. Convictions: feed-gap bridging, open-end dl =
   b ln2/pi (structure AND referee), dx chosen so dl rasterizes
   exactly.
2. ADAPTIVE BAND SYNTHESIS (mom/absweep.py): vector fit, shared
   poles, complex LS (real-stacked LS forces complex-pole
   residues real - convicted); two-model adaptive sampling with
   exploration-weighted picks. GATE = NEAR-MISS BLOCKER, banked:
   12 points reproduce the sharp N=3 filter to 0.21 dB worst
   (passband 0.001 dB) vs the 0.1 dB target; weighting ladder
   recorded (1/|S| 0.38 dB - skirts dominate 1e4x; 1/sqrt|S|
   10.7 dB unstable); dB-uniform basis = M3.8 item.
3. VIA-PORT DE-EMBEDDING (mom/deembed.py): L-2L standards (strip
   ends AT the vias), symmetric series-jX/shunt-jB port fit;
   eps_eff within 1%, post-de-embed |S11| <= -30 dB at 3 widths.
4. LOSS ON THE BOARD PATH: sigma/tan_d -> board_to_mom(_ml);
   alpha_c ratio 1.011, alpha_d ratio 0.990 vs exact anchors
   through synthetic BoardGeometry; hackrf lossy GPU solve in
   the report.
5. WIRE-UP: m37 tests in the mom tier; tier + docs + memory
   below.

M3.8 (2026-07-31, commits 8c70b23/3c967ce/855be3d/07ad654/0bf05ff/
a4460e7): SONNET-BREADTH CLOSERS. ALL 4 GATES GREEN
(p37_thick.json).
1. THICK METAL: multi-sheet - faces at z/z+t + TWO mid sheets on
   the strip's EDGE columns (t/3, 2t/3). Wheeler Z0 within 0.887%
   worst-case at t/b 0.02+0.05, two widths; shift capture 96-97%.
   Convictions: 2-sheet stalls at ~90% capture at EVERY grid;
   side VIAS exactly no-op (z-current ~0 by symmetry - side
   walls carry x-current at height); margins must be PHYSICAL
   (>= 2b - cell-count margin pulled the t=0 control 2.2% low);
   cupyx lu_factor F-copies C-order input (solve_mixed now
   births the c64 LU F-ordered, peak down n^2*8 B - the 28k
   edge-augmented system OOM'd without it). Rautio 1-oz
   correction documented: -2.61 ohm vs Wheeler -2.77.
2. EDGE-SINGULAR BASIS (mom/edgebasis.py): Maxwell half-profile
   x rooftop, Fresnel closed-form transforms, ROW-GROUPED
   couplings (product-to-sum onto the fill's cmr/smu tables -
   O(rows) GEMMs + gathers; per-edge GEMMs convicted unusable at
   1202 edges). Rautio ladder 3.66/2.01/1.38% ->
   0.45/0.24/0.17% at 4/8/12 c/w - 8x at every pitch, 4 c/w
   WITH edges beats 12 c/w without. Default-off bit-identical;
   brute-force mode-sum regression 1e-10 (test_mom_m38).
3. ABSWEEP V2 (8c70b23): -30 dB-floor bounded weights,
   smallest-self-fit order (LOO-CV convicted), passivity-driven
   sampling + <=2% clamp. Pozar 0.011 dB @ 12 pts; branchline
   0.042 dB @ 7 pts - M3.7's 0.21 dB blocker closed 10x.
4. RE-BENCH FINDING: M3.7's "Pozar BW 6.7%" was interp CHORD
   BIAS, not solver error - vector-fit model extraction of the
   same rect sweep reads 0.42% (self-fit 0.008 dB, fc 0.54%).
   Edge basis on the filter: neutral (inband wobble from
   edge/rooftop overlap at 2-cell gaps - research note). Band
   metrics now extract from rational models, never point interp.
5. WIRE-UP: m38 tests in mom tier (5 tests, 6 s); rig tier 64
   passed in 4m03s (< 8 min gate); local tier estimated ~7m36s
   (7m27s baseline + 9 s m38), un-niced re-measure pending user
   go-ahead (box was in use). Docs M3.8 section; memory updated
   (GPU1 event #5 mid-run: hard crash+reboot at 100% GPU1 load -
   all banking redone GPU0-only; llm-env = rig cupy python).

M3.9 (2026-08-01, commits 97b0b83/26793ce/8ad9249/1018ee4/+):
PRODUCT LOOP - ONE COMMAND, BOARD TO TOUCHSTONE. ALL GATES GREEN
(p38_product.json).
1. CLI (`python -m mom`, mom/cli.py + touchstone.py): .kicad_pcb
   (IPC extraction) or BoardGeometry pkl -> board_to_mom_ml ->
   via-gap ports -> absweep band synthesis -> .sNp + report.json.
   Gates: Touchstone round-trip passive/recip (sv-1 ~ 4e-11 from
   9-digit RI); rerun bit-identical; CPU fallback 8.8k DOFs 17 s;
   GPU band 0.5-4 GHz in 8 adaptive solves / 9.3 s. Bridge model
   CACHE keyed by (geometry, params) hash - jetson_can's
   ~95 min mask-mode polygon rasterization vs a 212 s solve was
   the convicted dominator. Dense-ceiling guard (--force): the
   DOF estimator undercounts pour boards (423k at cap 9000).
2. THICK METAL ON THE BOARD PATH: board_to_mom_ml(thickness_um=
   um|'stackup') -> M3.8 multi-sheet + port via barrels continued
   THROUGH the metal + edge-column stitching. Conviction ladder:
   floating top face = 11% of Wheeler shift; + barrel ties = 80%;
   the residual +1.6% eps_eff was L-2L FIXTURE bias (t=0 control
   reads the same; thick-thin differential 0.05%). Gate: Z0
   0.925% vs Wheeler at t=35um through the REAL bridge (<=1.2%);
   thin control 0.125% vs Cohn; thickness=None bit-identical.
   Fixture trap: full-span traces SHORT into the PEC box walls.
3. LOSS VIA CLI: --loss 5.8e7:0.02 on hackrf_lna_c1 - strictly
   passive (sv 0.99798), S21 drops vs lossless; lossless CLI
   output dS 1e-14 vs banked.
4. GAUNTLET V5: the CLI as a subprocess on all 10 banked
   solvable nets, per-net pour_mode from the p34 bank (the M3.4
   trap RE-convicted at product scale: mask-mode pours explode
   drop-banked nets to 87k-16M DOFs; --force turned the guard
   into a PB allocation). 10/10 clean, max dS vs banked 1e-10,
   cold wall 348 s / warm 262 s (<= 30 min gate).
5. WIRE-UP: m39 tests (CLI end-to-end synthetic board, round-
   trip, thick invariants, stackup pull) in mom tier; rig tier
   68 passed 4m18s; local estimated ~7m45s (un-niced re-measure
   pending); docs/product_loop.md + README quickstart; memory.

## M3.10 - differential + wideband honesty (2026-08-04)

Goal: close the four gaps the TC1/bridge3090 campaign named.
All on dev-box CPU (niced) - the rig is BENCHED: three hard
reboots on 2026-08-04, two of them minutes into GPU0-only jobs
with GPU1 idle; box-level power suspect; also drops off the
network while idle (USB NIC). No rig GPU work until repaired.

1. DIFFERENTIAL: mom/mixedmode.py + net-tagged iports + CLI
   --diff NETP,NETN -> <name>_mm.sNp (DD ref 100 / CC ref 25).
   Gate: edge-coupled stripline vs Cohn exact - Z0_odd 0.82%,
   Z0_even 0.87% (<=2%), MM recip 8.5e-13, passivity 1+5e-13.
   TRAP: strip edges must land exactly on grid lines (half-cell
   mask rounding = +2.7% Z0 on both modes); port sites must sit
   inside trace ends or sanitize drops them.
2. EDGE BASIS ON PRODUCT PATH: CONVICTED BLOCKER. Wall-gap
   ports (M3.8's validation context) drive strips+edges
   together; interior via ports couple via strip-only junction
   charge -> port reads OPEN at every width (thru |S21| 0.0008 /
   0.029 vs plain 0.85 / 0.999 at 3 / 8 c/w; Tikhonov to 0.5x
   diag does not recover). Fix = edge-subspace via-junction
   columns + edge current in the measurement. CLI --edge exits
   with the pointer; solve_iports(edge='unsafe') reproduces.
3. WIDEBAND HONESTY: fit written only if absweep converged AND
   fitted grid passive (sv<=1.005) else linear point solves +
   band_mode=points_fallback; validity block = dx vs lambda/20
   + in-band box modes. Gates: thru fit path dS 7.6e-4 vs
   direct; 0.2-13 GHz thru lists modes + falls back (dS 1e-8);
   NVHS 13 GHz refuses sigma=2.14 fit, points 1+1e-10 passive.
4. PAIR PROOF: NV12_L0L0 P+N one model (7k DOFs, 4 stations),
   SDD11 -10..-14 dB / SDD21 -4 dB; Zdiff 102.8 vs 85 ohm rule
   (+21%, RECORDED - 2 c/w coarse-width bias, edge blocker).
   bridge3090 artifact page updated (SDD plates).
5. COUPON PANEL v1: pcbnew-generated 2-layer board, DRC 0/0,
   26 gerber+drill files, predicted .s2p x3 (all honest point
   fallbacks; box modes listed), README honesty box.
   out/coupon_v1/ = overlay-and-done when a VNA exists.
Wire-up: mom tier 68 passed + 3 skipped in 4m39s local (niced,
under contention); RIG TIER DEFERRED to rig repair (CPU tier
will run there; matplotlib/scipy tests skip by design). Banked:
validation/reports/p39_diff.json (5 sections).

## ws3 GPU restoration (2026-08-05)

User: "restart work on workstation3" — ws3 has an RTX 3090
(sm_86) again; the P5000 moved to the dev box. The two parked
GPU items closed the same morning, no rig involved:
1. CUDA CANARY REVIVED: dev box has nvcc 12.0 + cmake and the
   Jul-20 core/build was already multi-arch (sm_61+sm_86), so
   the canary no longer depends on rig builds. The prebuilt .so
   was STALE (missing ff_halo_pack_axis from the P2 axis-
   agnostic split) — rebuilt on dev, pushed, md5-verified.
   Tier on the 3090: 41 passed + 8 dual-GPU skips (3:20), halo
   7/7 after rebuild, march_throughput pass, perf_guard 101.9%
   / 100.5% vs recorded 3090 baselines (run at 36 C).
2. MOM TIER (GPU, the deferred one): 71 passed, ZERO skips,
   1m51s — fastest tier box (rig 4m18s, dev niced 4m39s).
   Env: ~/ff-venv (get-pip bootstrap; numpy 2.5.1, scipy 1.18,
   cupy 14.1.1 + nvidia-*-cu12 wheels + cupy[ctk] headers — no
   system CUDA toolkit on ws3). FFDTD tier keeps using the old
   ~/opt/ff-venv + LD_LIBRARY_PATH=~/opt/lib.
Rig remains BENCHED (box-level crash suspect, 2026-08-04);
ws3 is the GPU box for solves and both GPU CI tiers.
