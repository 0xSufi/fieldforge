# ffdtd bandwidth model (P1 prep)

FDTD is memory-bandwidth-bound on every GPU we target; this note fixes the
arithmetic so kernel budgets and speedup claims stay honest (ROADMAP §0).
Every published number must name its hardware and quote this model's bound.

## Bytes per cell-update (FP32, 3D Yee)

Per full timestep a cell updates 6 field components. Minimum traffic per
component update (perfect caching of neighbor reuse, coefficient tables in
L2/const):

| stream | bytes |
|---|---|
| read own component | 4 |
| read 4 neighbor components (shared via cache between cells, amortized) | ~8 effective |
| read material index/coefficients (uint8 index + cached table) | ~1–4 |
| write own component | 4 |

Effective: **~17–21 B per component-update**, x6 components -> **~36 B/cell-update**
naive bound ~ 120 B; achieving <=40 B/cell needs z-slab register-tiling
(each Ez plane read once, carried in registers/smem while three H planes
stream) - the standard achievable target published for tuned kernels.

Auxiliary regions add traffic: CPML sheels (12 psi arrays but only in
8-16-cell shells: <10% of cells on large grids), dispersive (Debye 1-pole:
+2 arrays over dielectric cells), DFT accumulation (batched per-port
surfaces only).

## Predicted ceilings (36 B/cell-update)

| device | BW (GB/s) | ceiling (Gcells/s) | realistic (60-70%) |
|---|---|---|---|
| Quadro P5000 (dev canary, sm_61) | 288 | 8.0 | 0.3–0.4 (older arch, no L2 residency control) |
| RTX 3090 (sm_86) | 936 | 26 | **1–2** (published tuned-kernel range) |
| 2x3090 NVLink halo | 2x936 | 52 | 2–4 (halo overlap efficiency 85-95%) |
| DGX Spark GB10 | ~273 | 7.6 | 0.3–0.5 (capacity node: ~1 Gcell grids) |

The CPU number to beat (P0.8 records it in `validation/baselines.json`):
openEMS SSE+multithread on the 128-thread EPYC rig — expected 0.1–0.3
Gcells/s on production grids. Single-3090 target >=10x that measurement.
**Blocked: `binyu@server` is powered off (WoL attempted 2026-07-19,
no response) — baseline lands when the host is back.**
(Resolved 2026-07-19: measured best 670 MC/s @48t on a 53M-cell graded
grid — `openems-epyc-53M-sweep` in baselines.json.)

## FPGA aside: Alveo U50 (evaluated 2026-07-20, not pursued)

Asked-and-answered with the same arithmetic; kept here so the question
does not resurface without numbers.

- **Bandwidth bound.** 8 GB HBM2 at ~316 GB/s. A streaming FPGA kernel
  can genuinely hit the two-pass minimum of 48 B/cell-update (line
  buffers hold the stencil window; no halo redundancy — better than the
  63 B/cell our tuned march kernel measures). Ceiling 316/48 =
  **6.6 Gc/s**, realistic ~**4.5–5 Gc/s** at 75% HBM efficiency.
  The single 3090 measures 9.6–11.1 (and 10.0 with full physics on,
  `p12_fullphys.json`).
- **Temporal blocking doesn't rescue it at our plane sizes.** T chained
  timestep engines divide traffic by T, but each stage needs ~3 XY
  planes of all 6 components on-chip: 6–8 MB/plane on our board grids
  against ~28 MB URAM+BRAM = T=1 for plane streaming; XY-tiled blocking
  buys T~3–4 before on-chip capacity AND the DSP budget bind (~24
  FMA/cell-update lands at the XCU50's 5952 DSPs near 100% packing).
  Published FPGA FDTD with temporal blocking on comparable parts: 3–9
  Gc/s FP32. Realistic for our feature set: **3–6 Gc/s** — and CPML's
  12 psi shell arrays are genuinely painful inside a temporal pipeline.
- **Capacity:** ~30 B/cell -> ~250 Mcell grids. Fine for boards.
- **Where it would win:** power (75 W vs 350 W, ~2–3x Gc/s/W at the
  optimistic end) and it still beats the 670 MC/s CPU baseline 5–9x.
  An 18-bit fixed-point variant would ~2x all of the above but breaks
  the FP32-referenced validation gates without a dedicated error-budget
  study.

**Verdict: sidegrade-to-downgrade vs the 3090 we own — ~2–3x slower at
the realistic point for 6–12 months of HLS/RTL (CPML + graded mesh +
ports reimplemented). Only interesting if the mission becomes
watts-constrained edge deployment or many-card streaming; multi-GPU
(P1.3 NVLink, parked) covers the scaling case with existing code.**

## Measured: fused z-march kernel (P1.2, yee3d_march.cu)

The "z-slab register tiling -> <=40 B/cell -> ~26 Gc/s" paragraph above
was an idealized model. Building and profiling the fused kernel (ncu,
RTX 3090, 256^3) corrected it:

- **Fusion forces ping-pong buffers.** A single-pass H+E kernel has
  inter-block dependencies at tile seams; the race-free formulation
  reads old fields and writes new ones (12 arrays). Floor = 48 B/cell
  + halo redundancy, NOT 36 B/cell (which assumes in-place fusion that
  cannot be made race-free without grid-wide sync per plane).
- **Measured traffic: 63 B/cell** (ncu dram bytes, 66x10 halo tiles)
  -> hard ceiling 936/63 = **14.9 Gc/s** at 100% DRAM efficiency.
- **Measured throughput: 11.1 Gc/s @ 512^3** (75% of the traffic
  ceiling; naive pair: 9.6). Levers that got it there: 2-slot smem
  pipeline + register carry (3 blocks/SM), ONE barrier per plane
  (was 34% barrier-stall at two), z-chunking via blockIdx.z with
  1-plane pre-roll (wave-quantization fix: 512-block grids ran 3
  partial waves = 69% utilization), __ldcs/__stcs cache hints.
- P5000: march 3.25 vs naive 2.77 Gc/s @256^3 (1.17x).
- Cost: ping-pong doubles field memory -> march is the speed path for
  grids that fit twice; the naive engine remains the capacity + CPML +
  ports path until P1.3 fuses those features.
- Next real lever (NOT taken in P1.2): T=2 temporal blocking, traffic
  ~35 B/cell -> ~2x, at 2x smem, skewed halos, and a much harder
  correctness argument. Deferred; measured honesty over model optimism.

## Memory sizing

FP32 fields: 6 x 4 B = 24 B/cell. +CPML psi (12 x 4 B in shells), +Debye
(8 B/cell in substrate), +DFT (per-frequency port surfaces). Whole-board
budget ~60–100 B/cell -> 24 GB 3090 holds **250–400 Mcells**; Spark's
128 GB unified holds **~1.3–2 Gcells**.

## Kernel skeleton status (P0.9)

`core/` carries the 1D Yee skeleton compiled for sm_61 + sm_86 with the
exact-advection gate (Courant=1 pulse marches one cell per step; any
indexing or update-ordering bug fails it). The 3D kernel family (P1.1)
inherits its build + test harness.
