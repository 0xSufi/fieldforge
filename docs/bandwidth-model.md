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
