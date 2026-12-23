# Shielded MoM (M3.2)

The P3 gateway solver: planar metal in a rectangular PEC box over an
N-layer stack, solved by spectral modal sums — the Sonnet-style
architecture. Discrete spectrum, no Sommerfeld integrals, no singular
quadrature; the free-space RWG kernel (M3.1, `mom/{mie,mesh,efie}`)
stays as the open-region reference.

## Formulation (`mom/shielded.py`)

Box: `x∈[0,a]`, `y∈[0,b]`, PEC side walls, PEC ground `z=0`, PEC
cover `z=c`. Layers stack bottom-up; surface currents live at ONE
layer interface (multi-level metal needs Michalski formulation-C
care — deliberately out of scope for M3.2).

Per mode `(kx, ky) = (mπ/a, nπ/b)`, a transmission-line solve toward
both shorts gives the parallel immittances `Z_TM, Z_TE`, whence the
EFIE dyad and the mixed-potential split

    Gxx~  = -(kx² Z_TM + ky² Z_TE)/kρ²
    G_A~  = Z_TE/(jω)
    K_Φ~  = jω (Z_TM - Z_TE)/kρ²         (e^{+jωt} throughout)

Numerical safety: `tan` in the overflow-stable
`(tan x + j tanh y)/(1 - j tan x tanh y)` form, `Im(kz) ≤ 0`, layer
cascade normalized by the characteristic impedance.

**Validated by** (`tests/test_mom_shielded.py`, numbers in
`validation/reports/p31_shielded.json`): free-space TL limits
(1e-10), layer-split invariance (1e-12), cavity resonances vs
analytic `f_mnp` both polarizations (1e-9), MPIE↔dyad identity
(1e-12), and the uniform-box modal sum vs a PEC-image-lattice
expansion (1e-3) — two structurally unrelated series for the same
physics.

**Caveat — the z=z' point kernel:** on the source plane the modal
series is only sigma-summable (raw square truncation does not
converge; Lanczos-smoothed values drift slowly). Never gate or
compute against it. Off-plane (`e^{-kρ|Δz|}` decay) or through
smooth basis transforms (below) the sums converge absolutely.

## Rooftop Galerkin fill (`mom/rooftop.py`)

Uniform staggered grid over the box floor plan; metal is a boolean
cell mask. x/y rooftops on interior edges; **wall-attached half
rooftops** carry current into the side walls (image theory halves
their transform). Basis transforms are analytic (`sinc²`/`sinc`),
so Galerkin elements are absolutely convergent modal sums; products
of grid-aligned cos/sin collapse onto difference/sum lattices — one
GEMM-built cosine kernel per co-polarized block plus a half-integer
sine kernel for the cross block, then pure gathers. `km≈8` modes per
grid Nyquist suffices at the gate tolerances.

Ports are wall delta gaps (`wall_port_rhs`): the basis-width factor
lives in the RHS (`V_b = dy`) and `Zin = V0/(Σ I·dy)` — the M3.1
delta-gap lesson. **The gap discontinuity is a SHUNT capacitance**:
an admittance-linear fit `Im(Yin) = -cot(βa)/Z0 + ωCp` lands on
Cohn's exact stripline Z0 within ~1.4%; a series-L fit misses by 30%
near the half-wave pole. Gates: symmetry 1e-10 (L-bend), Z0 vs Cohn
≤2% at w/b 0.5/1/2, two-length quarter-wave stubs give uniform
stripline `eps_eff = eps_r` to 1e-4 (exact TEM anchor) and boxed
microstrip within 2% of Hammerstad.

## Two-port S-params (`mom/ports.py`)

Wall gaps at both x-walls; an unexcited gap is a short, so solving
with unit gap voltages gives Y columns directly. Port 2's row and
column are negated (at the `xa` wall +x current exits the network).
`S = (1+z0Y)^{-1}(1-z0Y)`; L/2L eigenvalue method for γ (needs no
port model; disambiguate by phase sign, valid `β·ΔL < π`);
de-embedding subtracts `jωCp` per port. Gates: reciprocity ~1e-15,
passivity to 4e-16, β within 2.4e-6 of exact TEM, post-de-embed
|S11| < 0.03 at the Cohn reference. Raw S11 is no de-embed baseline:
the two port reflections interference-null at some frequencies.

## Box-size caveats

- Side walls are part of the physics, not an approximation artifact.
  For "open-like" answers keep walls ≳2 ground-spacings from the
  metal (stripline fields decay ~`e^{-πd/c}`).
- Below the first box resonance everything is smooth; near `f_mnp`
  of the loaded cavity the TL denominators are genuinely resonant —
  physical, but don't put a gate frequency on top of one.
- `β·ΔL < π` for L/2L; pick the line-length pair accordingly.

## FDTD cross-checks (both green, `p31_shielded.json`)

- **Resonator fr**: MoM σ_min resonance of the p22 canonical
  shielded microstrip resonator vs the banked FDTD ring-down fr:
  **+0.42% / 0.00%** at L = 25/35 mm (gate 1.5%). The effective FDTD
  stack was convicted by elimination — dielectric cells under the
  strip sheet with a one-cell air gap at the ground sheet; the wrong
  stacks miss by ±12%.
- **Coupled-line S21**: sealed-box coupled-stripline section, FDTD
  twin run on ws3 (`gen_p31_fdtd_coupled.py`: canonical fields +
  SIBC strips + GpuPort columns; `sealed=True` skips CPML). In the
  coupling band (≥3.5 GHz) MoM–FDTD ≤ 0.7 dB (gate 1 dB) - on a port
  whose V left out the gap's first cell; with it (2026-12-23) +1.36 dB
  at 3.5 GHz, ≤ 0.33 dB from 4 GHz (`docs/quality-plan.md`). Below
  3 GHz the FDTD reads up to +3.5 dB hot; the exact-TEM arbitration
  model (Cohn even/odd section, open arms deleted, feed lines
  cascaded) sides with MoM — **MoM ≤ 0.5 dB from exact TEM at low f
  and ≤ 1 dB everywhere** — convicting the FDTD low-band excess as a
  port-construction artifact. Floor control (non-overlapping
  strips): −53..−78 dB.
- FDTD-driver trap for the record: the column must reach the floor or
  the termination floats on a series C (symptom: S11 = 0 dB flat, S21
  ~20 dB low). Before copper was sheet material it started one cell
  above the floor and the base was plugged with PEC; now its base cell
  is the feed, which the canonical push keeps as a resistor.

## Next (M3.3)

Via barrels + multi-level routed metal (Michalski formulation-C),
y-wall / interior ports and multi-port S, coplanar-pour port
handling — the `BridgeError` list below is the concrete work list.

## KiCad bridge (`mom/board.py`)

`board_to_mom(geometry)` maps an extracted `BoardGeometry` onto the
solver: ONE routed copper layer becomes the rooftop mask at a stack
interface; every other copper layer must be a full plane (box floor
/ cover; no top plane → synthetic air cover, `cover_air_factor`).
Grid: `dx = w_min/cells_per_w` with `w_min = 2·Area/Perimeter` per
routed polygon (exact for long rects), snapped to divide the board
extent; cell = metal when its center is inside (even-odd, holes).
Extraction emits one `CopperLayerGeometry` per net per layer — the
bridge merges per layer; signal-net copper touching the x board
edges becomes wall-gap ports. Validated: the p31 coupon through the
bridge is bit-identical (ΔS = 0.0) to the direct-mask model;
bridged microstrip εeff within 2% of the direct stack.

**Limitations (= the M3.3 work list), enforced as `BridgeError`s:**
via barrels; routed metal on more than one level (the real
`hackrf_lna_c1` extraction hits both); y-edge feeds (rotate the
board); coplanar pours share the routed level but port detection is
signal-net only.

## Conductor loss (`RooftopZ(sigma=...)`)

Strip sheets: impedance-boundary Gram term `(Zs/2)·⟨B_m,B_n⟩` —
equal two-face split of the thin-strip current (parallel faces;
the FDTD v1 lesson says `Zs(Jb+Jt)²` overcounts). Floor/cover
planes: full Leontovich `Zs = Rs(1+j)` terminating the per-mode TL
cascades (`z_pars(..., wall_zs=)`). `sigma=None` is bit-identical
PEC. Anchors: wide-strip stripline vs the exact closed form
`α = 2Rs√εr/(η0·b)` → ratios 1.017/1.019; canonical microstrip vs
`wheeler_alpha_c` → 1.105/1.113. Do NOT reference the `w−2d/b+2d`
incremental form for zero-thickness strips (no strip-face term,
undercounts ~2×). α extraction via L/2L `Re(γ)` obeys the
`β·ΔL < π` branch limit — beyond it α reads negative.

## Sweeps

All f-independent tables (mode grids, sinc prefactors, GEMM
cos/sin tables; Gram when sigma is set) are cached on first
`assemble()`: bit-identical results, 100-pt two-port sweep of the
coupon in ~23 s CPU (~230 ms/pt). Since M3.5 the gather index
lattices are computed on the fly in row tiles instead of cached —
at real-board sizes they cost more memory than Z itself.

## M3.3: multi-level metal, vias, interior ports

- **Transfer immittances** (`z_transfer`): one interface-ladder pass
  caches (Zdn, Zup) per interface; overflow-stable per-layer voltage
  ratios walk between any two interfaces. Exact at the degenerate
  limit (= `z_pars`, <1e-13), reciprocal <1e-13. Formulation-C note:
  assembly consumes dyad blocks built from Zt directly — the
  multi-interface K_Φ ambiguity never enters the matrix.
- **`MultiRooftopZ`**: per-level diagonal blocks delegate to the
  single-level path (bit-identical); cross blocks share the GEMM
  tables. Anchor: broadside pair at quarter heights — the odd mode's
  image problem is a CENTERED stripline (Cohn exact): ≤1% vs the
  half-box solve, ≤3% vs Cohn at two widths.
- **Broadside FDTD cross-check (gate d, `p32_broadside.json`)**:
  three instruments on the sealed 24×24×2 mm twin. An exact-TEM
  referee (uniform εr in a PEC box → TEM exact below the box-mode
  cutoff 4.21 GHz; 2-D electrostatic BEM gives Z0e/Z0o/Z0s, Cohn
  anchors ~0.5%; coupled-line network with open arms + feeds) puts
  **MoM within 0.44 dB** in its clean window ≤3.1 GHz — gate met by
  arbitration. The FDTD twin reads +2.4 dB hot at 1.6 GHz while
  time-converged (0.006 dB at 2× steps) AND grid-converged (≤0.71 dB
  at 2× resolution) - on the sheet-copper engine (2026-12-23) +2.1 dB,
  0.004 dB, ≤0.52 dB: the p31 port-construction artifact
  re-convicted, not discretization. Above ~3.5 GHz the referee
  itself omits box-mode tunneling (evanescent decay length ≥18 mm ≈
  the box) — MoM/FDTD straddle it ±1.9 dB there, reported unjudged.
  MoM's own mode truncation: km 8→12 moves S21 by 0.002 dB.
  FDTD-driver trap for the record: the canonical-fields construction
  had SC-hard-wired snapping — at SC = 0.0625 the painted B.Cu sheet
  lands at k=1, a `[:, :, 0]` SIBC cleanup misses it, and the
  leftover near-PEC plane one cell above the floor shorts the box
  (S21 30+ dB low). Sheet k-index and port base plug now follow SC.
- **Vias** (`mom/via.py`): TM-only vertical tube; section Green's
  function validated against a dense 1-D BVP solver (1e-10..1e-13)
  BEFORE touching the matrix. Two convicted traps: the via DOF is
  TOTAL current (density I/(dx·dy) — forgetting it reads Z_vv nine
  orders low) and Ampère's z-curl gives Ez a DIRECT −j̃z/(jωε) term
  besides the TL response. Via-thru adds a real series L (~0.6 nH,
  excess phase ∝ ω); grounded stubs are inductive; interior
  via-gap-fed L/2L γ matches exact TEM <0.5% — but the strip must
  END at the via ports (interior taps on a longer strip change the
  outer stubs between L/2L configs and read a purely real γ).
- **Bridge v2** (`board_to_mom_ml`): reference planes may be GND
  POURS (rasterized coverage ≥0.80); signal routing on/past a
  reference is truncated there (the net continues through a via =
  interior port — the model is the routed segment between reference
  points); masks are SIGNAL copper only (coplanar pours dropped +
  recorded); signal vias leaving the stack become interior ports;
  invalid/duplicate pad sites are sanitized with auto segment-end
  feeds as fallback (extraction PortSpec coords are not
  clip-adjusted — upstream caveat). hackrf_lna_c1 solves end-to-end
  (reciprocity 4e-13, passivity 1.0000). Per-net gauntlet map table
  in `p32_ml.json`.
- v1 limits: |kz|·d < 650 guard (cross-layer via mutuals and
  pour-aware masks landed in M3.4 below).

## M3.4: real-board coverage (bridge v3 + via mutuals + scale)

- **Pours as modeled metal** (`board_to_mom_ml`, M3.4a): coplanar
  pours JOIN the mask (`pour_mode="mask"`; `"drop"` restores the
  M3.3 signal-only masks). Boards with NO qualifying reference
  (sparse-pour 2-layer) fall back to **pour-metal mode**: every
  copper layer becomes a modeled level (signal + pour merged),
  synthetic air floor/cover (8× the copper span), pours grounded
  through their wall attach + GND stitching span vias, and pad
  ports become SERIES-V SPAN vias between the signal cell and the
  facing pour cell (a floor ground-via would be a stub through the
  air standoff). Gates: pour-in-mask coupon bridged vs direct
  bit-identical (<1e-12); dense pour modeled-as-metal vs
  idealized-floor microstrip **eps_eff AND Z0 within 1%**.
  `clip_geometry` now filters ports to the window; PortSpecs are
  net-filtered; floating pour islands recorded.
- **Outer routing / mirrored sandwich** (M3.4b): routed layers are
  partitioned into groups by the reference planes; a group's floor
  is the NEAREST ref below it (cover = nearest above, else air).
  The M3.3 choice (group on the globally deepest ref) is kept
  bit-compatible when it exists; a group with a ref only ABOVE it
  is modeled by mirroring z — metal behind the new floor is
  shielded away and excluded (this also fixes the M3.3 mis-model
  that spanned levels across an interior reference plane, e.g.
  jetson CSI In5+In3 across the In4 plane). Gates: mirrored
  fixture ΔS = 0.0 vs its upright twin; bridged eps_eff within 2%
  of Hammerstad through the flip path.
- **Cross-layer via mutuals** (M3.4c, `cross_layer_x`): current is
  continuous across the shunt-free interface cascade, so the
  mutual is a chained integral — source-section end current
  (`i_hi`/`i_lo`), per-layer transfer ratios (`1/f_hi(0)` up,
  `1/f_lo(d)` down), analytic ∫I dz in the observation layer; no
  direct term off the source layer; kernel −g_i·g_j·X. Validated
  BEFORE the matrix against the stacked dense reference
  `tl_stack_bvp`: near-layer X and same-layer dbl to 1e-6;
  split-layer series identity Zaa+Zbb+2Zab = Z_unsplit to 1e-12;
  X reciprocity machine-exact. **Trap: the eps-weighted form
  g·X is NOT the invariant — G_I symmetry makes X itself
  reciprocal.** Deep-decayed far couplings can sit below a dense
  reference's float64 floor — the 'reference' is then noise while
  the chain (all decaying factors) stays exact.
- **Evanescent dbl fix**: the M3.3 Gauss-16 quadrature of the
  same-layer double integral is unconverged for evanescent modes
  (2e-4 at |kz|d = 31; worse toward the fine-board |kz|d ~ 300
  tail) — the integrand carries an e^{|kz|(2z−d)} boundary layer.
  |kz|d ≥ 15 now uses the exact closed form in the
  decaying-exponential basis (ρ = (1−r)/(1+r) reflections,
  stable at any |kz|d); `i_flo`/`i_fhi` are exact. Top-layer vias
  terminate on the PEC cover.
- **Scale** (M3.4c): the dense path is BLAS-bound — the Debian
  reference BLAS costs 15× (hackrf 8710 DOFs: 207 s → 14 s
  pipeline with an OpenBLAS numpy wheel). `dense_cap=None`
  disables the auto-coarsen for native-grid solves:
  hackrf_lna_c1 native = 24 490 DOFs, 91 s/pt, passivity 1.0,
  recip 1e-15. The 9k default cap plus one auto-coarsen is
  unchanged; over-cap models are recorded honestly
  (`over_dense_cap`).
- **Gauntlet v2** (`gen_p33_gauntlet.py` → `p33_gauntlet.json`):
  the 13-net map table through bridge v3; nets over the solve
  budget retry with `pour_mode="drop"` before being recorded
  blocked-on-scale. Result: **13/13 mapped, 10 solved clean**
  (passivity ≤ 1, recip < 1e-9; targets ≥12/≥4 met). Blockers,
  honest: cp_exp_pulse/ramp are pour_metal-mode DOF blowups
  (423k/233k, drop-mode identical — pours ARE the model there);
  cp_hubble_adc's fine grid trips the `|kz|d < 650` via-table
  float guard. The run surfaced two fixes: `s_from_y` hard-coded
  `eye(2)` and crashed every >2-port net (M3.4 made those
  reachable; now `eye(n)`), and `np.trapz` is gone in numpy 2.x
  (test references now use a `trapezoid` compat alias —
  the whole tier is green on numpy 1.26 and 2.5).
- **Native-vs-coarsened (gate d)**: native solves easily (24 490
  DOFs 91 s local / 47 s on the 128-thread server; 30 992 DOFs
  166 s), ΔS11 = 0.0. ΔS21 = 0.925 dB — CONVICTED as a metric
  artifact: the coupling is a −64 dB pad-gap C (8e-5 linear),
  and the 7/8/9 c/w ladder reads −63.05/−63.84/−63.20 dB —
  non-monotonic ±0.4 dB scatter from the rasterized gap width
  snapping with dx (a 12.5 % dx step may not move 0.64 dB under
  power-law convergence when the 100 % step moved 0.92). Grid
  ceiling: 12 c/w trips the `|kz|d < 650` guard
  (max|kz|d ≈ √2·km·π·d/dx: ~554 at 8 c/w, ~831 at 12) —
  ~9 c/w is the finest guard-safe grid on this stack.

## M3.5: GPU MoM on the rig (single-source fill + mixed LU + spectral)

- **Single-source GPU fill**: `RooftopZ`/`MultiRooftopZ.assemble`
  and `extend_with_vias` take an array module (`xp=numpy|cupy`) and
  run the SAME code on either device; `z_pars`/`z_transfer`/via
  tables are xp-generic (`mom.shielded.xp_of`). Two structural
  changes make this fit a 24 GB GeForce: gather index lattices are
  computed on the fly in row tiles (`_TILE`=4096 — the M3.4 cached
  n² index tables cost more memory than Z itself at real-board
  sizes, and tiling bounds temps to O(tile·n)), and the via-column
  einsum was replaced by the exact lattice-gather collapse (two
  small GEMMs + an O(n) gather — the einsum was ~half the CPU fill
  wall-clock). `solve_iports` preallocates the bordered matrix once
  and assembles into views (no z+zz double buffer). Gate numbers
  (hackrf_lna_c1 native, 24 490+2 DOFs, rig): CPU fill 39.8 s →
  GPU fill 1.10 s = **36×**, match 3.0e-16 rel (both gates:
  ≥20×, <1e-10).
- **GPU dense solve** (`FF_MOM_GPU=1`, CPU default unchanged):
  GeForce FP64 runs at 1/64 rate, so a complex128 LU on the 3090
  (76 s) LOSES to the 128-thread EPYC (34 s). `mom.gpu.solve_mixed`
  instead: symmetric diagonal equilibration (the MoM diagonal spans
  ~10 decades, rooftop vs via rows), complex64 LU of a Tikhonov-
  shifted copy (lam=1e-5 caps ‖M⁻¹‖ — the UNshifted c64 factor of
  this cond~2e8 matrix has near-zero pivots whose triangular solves
  overflow exactly on Krylov directions), then hand-rolled
  **FGMRES-IR** against the true complex128 operator (one n²
  matvec/iter — plain Richardson refinement DIVERGES at ×12/iter,
  convicted). Converges 31 iters to 9e-10 in 4.1 s. End-to-end
  hackrf native: **CPU 74.0 s → GPU 5.3 s**, dS 1.7e-13 (gate
  <1e-6). Stall fallback = HOST c128 LU (EPYC beats GeForce FP64).
- **Matrix-free spectral path** (`mom.spectral`, over-cap nets):
  on the uniform grid every horizontal block is a modal quadratic
  form, so the matvec never forms Z — scatter DOFs onto grid
  images, GEMM to mode space via the fill's own cos/sin tables,
  multiply per-level-pair spectral weights, transform back, gather.
  Exact (same sums reordered; matvec vs dense <1e-11, gated).
  Via/port DOFs join a BORDERED operator (`via_blocks`) — one
  Krylov solve per PORT, not per via column; inner Krylov runs on
  a complex64 cast (18 ms vs 398 ms matvec at 233k on GeForce)
  under complex128 outer refinement, with the CGS2 `_fgmres`
  engine (cupyx restarted GMRES diverges outright in c64 +
  Jacobi). **Scale conviction (cp_exp_ramp, 233k DOFs, 2 GHz)**:
  the operator costs 1.26 GB VRAM (dense would be 872 GB) but
  Jacobi-only Krylov STAGNATES ~1e-5 (6062 iters → 6.0e-5;
  m=600 unrestarted 5401 → 3.2e-5, 253 s) — clean S at this
  scale needs a multilevel/near-field preconditioner (M3.6).
  Spectral rows in `p34_gpu.json` carry explicit iterative-quality
  fields and never count toward `solved_clean`.
- **Gauntlet v3** (`gen_p34_gpu.py` → `p34_gpu.json`): the 13 nets
  through the GPU paths with per-net CPU-vs-GPU wall + dS.
  **13/13 mapped, 10 solved clean (target ≥10 met)**: 8 on the
  GPU dense path (9–25× per net, dS ≤ 5e-10, recip ≤ 8e-10), 2 on
  the guarded CPU path (jetson_can 5690 s recip 3e-18,
  cp_main_cv_a 378 s — their 307M/92M-mode grids exceed 24 GB
  VRAM; the guard estimates modes×10 + 1.5·n² c128 bytes and
  falls back with the reason recorded). Touchstone (.sNp, RI,
  50 Ω) per clean net to /data2/fieldforge/p34/. Blockers, honest:
  cp_exp_pulse/ramp spectral-GMRES stagnation (relres 4.6e-5 /
  8.0e-5 after ~2.4k iters/port — the M3.6 preconditioner item),
  cp_hubble_adc still trips the |kz|d guard on its drop grid.

## M3.6: the two M3.5 ceilings, sweeps, gauntlet v4

- **Fold-chunked spectral stage** (`_kc_tables` big path): the
  transform tables are periodic in the MODE index (cmr/cns every
  2nx/2ny rows exactly; smu/snv with (−1)^k), so the m/n mode sums
  FOLD onto one period in exact c128 before lattice-sized GEMMs —
  no big FP64 GEMMs and no precision trade (a c64 GEMM loses
  1e-3-class accuracy to modal cancellation, convicted). Sub-chunks
  inside fold blocks bound live temps; krho2/pre_* rebuild per
  sub-chunk from separable factors (the full-grid device tables
  alone were ~10 GB on jetson_can); pool defrag between assembly
  stages (mixed-size free lists exhausted 24 GB while "free").
  Gates: jetson_can drop 23.2k DOFs / **307M modes / 4 levels: GPU
  212.5 s vs 5690 s CPU = 26.8×**, dS vs banked S 2.8e-10;
  cp_main_cv_a 92M modes: **14.4 s vs 378 s = 26.3×**, dS 1.5e-9.
  CPU path bit-identical throughout.
- **Preconditioner: CONVICTED, three-way ladder** (cp_exp_ramp
  233k, 2 GHz): point-Jacobi 5401 iters → 3.2e-5; exact near-field
  tile blocks (`_TilePrec`, kept off-by-default under test) 2.8k/
  3.8k iters → **9.6e-3/1.7e-4, worse at 9× the cost**; two-level
  coarse grid (4× dx, exact shifted-c64 coarse LU, 91% dofs
  mapped, additive Jacobi) 5401+5401 iters → 6.7e-5/4.4e-5. The
  stagnation is a cluster of near-resonant pour/box modes whose
  fine structure neither local blocks nor a coarser operator
  represents — deflation / shifted-operator preconditioning is
  the open M3.7+ research item.
- **Band sweeps** (`gen_p35_sweep.py`): repeated `solve_iports`
  under `FF_MOM_GPU=1` reuses all frequency-independent tables and
  device caches — hackrf native 21 pts 0.5–4 GHz: first 6.89 s,
  rest max 5.57 s / mean 4.85 s (gate <8 s/pt); band .s2p in
  /data2/fieldforge/p35/.
- **Gauntlet v4** (`gen_p35_gpu.py` → `p35_gpu.json`): **13/13
  mapped, 10/10 solvable nets clean — ALL on GPU paths** (the
  ≥11 target presumed cp_exp landing via the preconditioner;
  with it convicted, 10 of 13 is the attainable maximum:
  hubble |kz|d-guarded, cp_exp pair Krylov-stagnated with the
  m36b ladder in their rows). jetson_can 212 s (26.8× vs its p34
  CPU wall), cp_main_cv_a 13.5 s (28×), dS vs banked CPU S
  6.3e-11 / 2.0e-10; `solve_mixed` tol 1e-10 (S-reciprocity
  lands at ~solver-tol on multi-port nets). Touchstone per clean
  net in /data2/fieldforge/p35/.

## M3.7: Sonnet-class last mile (benchmarks, ABS, de-embed, loss)

- **Published benchmark suite** (`gen_p36_bench.py` →
  `p36_bench.json`): three structures, each judged against a
  MACHINE-PRECISION reference (the Rautio philosophy). (1) The
  Rautio stripline standard (IEEE Trans. MTT 42(11) 1994 — the
  benchmark Sonnet publishes for itself): de-embedded |S11|
  −37.4 dB, S21 phase error 0.013° at 15 GHz, Z0 fit 1.38% at 12
  cells/w. (2) Pozar Ex 8.7 coupled-line BPF (N=3, 0.5 dB, 2 GHz,
  10%) in uniform-εr stripline vs the exact as-built TEM cascade:
  fc 1.0%, BW 6.7%, in-band 0.22 dB. (3) Branch-line hybrid vs
  the exact TEM nodal network: through/coupled within 0.13 dB at
  f0, isolation/return −21.6 dB. Realization lessons convicted en
  route: feeds wider than their strip bridge coupling gaps; open
  ends need the exact stripline Δl = b·ln2/π shortening AND an
  as-built referee (stub-loaded coupled core — a full-length
  coupled referee overstates BW by 18%); pick dx so Δl rasterizes
  exactly.
- **Adaptive band synthesis** (`mom/absweep.py`): Gustavsen-
  Semlyen vector fitting with shared poles across all S entries
  (complex LS — real-stacked LS silently forces complex-pole
  residues real); adaptive sampling adds points where n and n−1
  pole-pair models disagree most, exploration-weighted. Result
  (banked as a near-miss blocker): 12 points reproduce the sharp
  benchmark filter to 0.21 dB worst-case (passband 0.001 dB) vs
  the 0.1 dB gate; the weighting ladder (1/|S| 0.38 dB, 1/√|S|
  unstable) is recorded — dB-uniform fitting over 60 dB dynamic
  range is the M3.8 item.
- **Interior via-port de-embedding** (`mom/deembed.py`): L-2L
  standards (strip ENDS at the vias — the M3.3 trap), symmetric
  (series jX, shunt jB) port error box by least squares, T-matrix
  de-embed. Gates: eps_eff from γ within 1% of εr; post-de-embed
  |S11| ≤ −30 dB referenced to the line's own Cohn Z0, three
  widths.
- **Loss on the board path**: `board_to_mom(_ml)(sigma=, tan_d=)`
  → complex-ε stacks (dielectric layers only, ε″>0 under e^{+jωt})
  + RooftopZ sigma. Conductor α ratio 1.011 vs the exact
  2Rs√εr/(η0 b) anchor; dielectric α ratio 0.990 vs
  πf√εr·tanδ/c0 — both through synthetic BoardGeometry fixtures,
  i.e. the real bridge path.

## M3.8: Sonnet-breadth closers (thick metal, edge basis, absweep v2)

- **Edge-singular basis** (`mom/edgebasis.py`): the longitudinal
  current diverges ~1/√d at strip edges; uniform rooftops eat the
  budget slowly (1.4% Z0 error at 12 cells/w). Augmentation: edge
  functions = x-rooftop × the Maxwell half-profile
  dy/(2√(dy·u)) on the edge cell row; the profile's y-transform
  is closed-form in Fresnel integrals and edges sit ON the
  lattice, so every coupling collapses through the fill's own
  cmr/smu tables — edges group by row, one mode-GEMM per distinct
  row plus product-to-sum gathers, O(perimeter) DOFs. Rautio Z0
  ladder: 3.66/2.01/1.38% (rect at 4/8/12 c/w) → 0.45/0.24/0.17%
  with edges — 8× at every pitch; 4 c/w WITH edges beats 12 c/w
  without. Default-off, rect block bit-identical. Regression:
  brute-force explicit mode sums to 1e-10 (`test_mom_edgebasis`).
- **Thick metal** (`validation/gen_p37_thick.py`): Sonnet-style
  multi-sheet model — the stack layer above the metal splits at
  z+t, both faces drive the wall gap in parallel, plus mid sheets
  (two, at t/3 and 2t/3, in the gated setting) restricted to the
  strip's EDGE columns: the
  conductor's side walls carry x-directed current at intermediate
  height, which two face sheets cannot represent (two sheets
  stall at ~90% of the Wheeler shift at every pitch; side VIAS
  change nothing — z-current there is ~zero by symmetry — the
  probe pair that convicted the physics). Referee: Wheeler/Wadell
  thickness-corrected Z0 (self-checked vs Cohn at t→0). Traps en
  route: cell-count margins shrink with the pitch (sidewall
  images pulled the t=0 control 2.2% below Cohn — margins must
  be PHYSICAL, ≥ 2 ground spacings), and cupyx `lu_factor`
  F-copies a C-order matrix even with `overwrite_a` (a second
  full c64 — `solve_mixed` now births the LU buffer F-ordered,
  peak down n²·8 bytes).
- **BW extraction finding** (`gen_p37_edge_pozar.py`): the M3.7
  Pozar "6.7% BW error" was measurement bias, not solver error —
  linear interp of 25 points chords under the band-edge knees and
  narrows the measured BW by ~5%. Rational-model extraction of
  the complex sweep (absweep machinery, self-fit < 0.05 dB) reads
  the SAME rect sweep at well under the 5% gate. The
  edge-augmented filter sweep carries inband wobble that degrades
  its own fit (edge/rooftop overlap conditioning at 2-cell gaps —
  research note): the edge win is Z0 convergence, not this
  benchmark.
- **Absweep v2** (`mom/absweep.py`): −30 dB-floor bounded
  relative weights (row-norm ratio ≤ 32×), smallest-self-fitting
  pole order (LOO-CV convicted: median over held-out points
  underfits resonant structures), passivity-violation-driven
  sampling + ≤2% post-hoc clamp, soft exploration discount.
  Pozar filter 0.011 dB @ 12 pts; branch-line 0.042 dB @ 7 pts —
  the M3.7 0.21 dB blocker closed at 10× margin.
- Gates + deltas banked in `validation/reports/p37_thick.json`
  (edge Pozar BW, thick Wheeler cases, Rautio t=35 µm 1-oz
  correction, summary roll-up vs p36).

## M3.10: differential + wideband honesty (mixed-mode, fit fallback)

- **Mixed-mode S** (`mom/mixedmode.py`): the solver stays
  single-ended; a P+N+GND geometry yields 2K ports which
  `pair_stations` groups into differential stations (nearest P/N
  cells; `board_to_mom_ml` tags every iport with its owning net in
  `meta["iport_nets"]` — via tuples stay 4-tuples). `mm_from_se`
  applies the orthogonal transform (d = (P−N)/√2, c = (P+N)/√2,
  order [d.. c..], DD ref 100 Ω / CC ref 25 Ω); `s_renorm` moves
  blocks between real reference impedances exactly (via Z).
  Gate (`gen_p39_diff.py`): edge-coupled stripline vs Cohn exact —
  Z0_odd 0.82%, Z0_even 0.87%, MM recip 8.5e-13. TRAP: strip
  edges must land exactly on grid lines; half-cell mask rounding
  read +2.7% on both modes.
- **Edge basis × via ports: CONVICTED** (`gen_p39_edge.py`): the
  M3.8 augmentation was validated with wall-gap ports that drive
  and measure strips+edges together; interior via ports couple
  through strip-divergence junction charge only and read as an
  OPEN at every width (thru |S21| 0.0008/0.029 vs plain
  0.85/0.999 at 3/8 cells per width; Tikhonov to 0.5× diag does
  not recover it). Fix = edge-subspace via-junction columns +
  edge current in the port measurement.
- **Wideband honesty** (CLI): rational fits are written only when
  absweep converged AND the fitted grid stays passive (sv ≤
  1.005); otherwise linear point solves are written and
  `band_mode` says so (the bridge3090 σ=1.29 trap closed).
  `validity` reports dx vs λ/20 at f_max + in-band box modes.
- Gates + numbers in `validation/reports/p39_diff.json`.
