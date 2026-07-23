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

**Validated by** (`tests/test_mom_m32.py`, numbers in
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
  coupling band (≥3.5 GHz) MoM–FDTD ≤ 0.7 dB (gate 1 dB). Below
  3 GHz the FDTD reads up to +3.5 dB hot; the exact-TEM arbitration
  model (Cohn even/odd section, open arms deleted, feed lines
  cascaded) sides with MoM — **MoM ≤ 0.5 dB from exact TEM at low f
  and ≤ 1 dB everywhere** — convicting the FDTD low-band excess as a
  port-construction artifact. Floor control (non-overlapping
  strips): −53..−78 dB.
- FDTD-driver trap for the record: the port resistor column starts
  one cell above the floor; the canonical-fields push removes the
  painted B.Cu cell it landed on. Plug the column base with PEC or
  the termination floats on a series C (symptom: S11 = 0 dB flat,
  S21 ~20 dB low).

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
cos/sin tables, gather lattices, Gram) are cached on first
`assemble()`: bit-identical results, 100-pt two-port sweep of the
coupon in ~23 s CPU (~230 ms/pt).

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
  at 2× resolution): the p31 port-construction artifact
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
- v1 limits: same-layer via-via mutuals only; |kz|·d < 650 guard;
  pour-aware masks and clip-adjusted pad ports are future work.
