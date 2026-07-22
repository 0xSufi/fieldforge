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

## Next

Thick-metal/loss models (SIBC-style Rs in the TL loads), multi-port,
and the KiCad `BoardGeometry` → mask path.
