# FieldForge product loop: board → Touchstone (M3.9)

ONE command from a KiCad board (or a banked geometry cache) to
S-parameters:

```
python -m mom board.kicad_pcb --nets CSI0_CLK_P,CSI0_CLK_N --band 0.5:4
python -m mom geoms.ffgeo.json.gz --name jetson_can --band 0.5:4 --out results/
```

Outputs: `<name>.sNp` (Touchstone v1, RI, 50 Ω) and
`<name>.report.json` (port map, DOFs, solved points, adaptive-fit
diagnostics, passivity/reciprocity, wall time).

## Pipeline

1. **Extract** — `.kicad_pcb` via the KiCad IPC session (needs the
   headless KiCad on the dev box), or load a geometry cache
   (`.ffgeo.json[.gz]`, written by `pyff.geomcache.save_geometry_cache`;
   `--name` selects the entry). The cache decouples solves from
   KiCad: extract once, sweep on the GPU rig. It is versioned JSON,
   not a pickle - `python -m mom` refuses `.pkl` input; convert old
   caches once with `python -m mom.migrate_cache old.pkl`.
2. **Bridge** — `board_to_mom_ml`: reference-plane detection, pour
   handling, via span DOFs, interior via-gap ports. Same defaults
   as the banked gauntlet (`pour_mode=mask`, `dense_cap=9000`).
3. **Solve** — dense GPU (FGMRES-IR mixed precision) when cupy is
   present (`--gpu auto`), numpy otherwise.
4. **Band synthesis** — `--band f0:f1` runs absweep (M3.8):
   vector-fit rational model, adaptive sampling, passivity-driven;
   `--points` caps the solve budget (default 12). The `.sNp` is
   the model sampled on `--grid` points, with the solved
   frequencies recorded in the header comments. `--band 2:2`
   solves one point (the regression path).

## Flags

- `--loss [SIGMA[:TAND]]` — conductor sigma (default copper
  5.8e7 S/m) and dielectric tan δ.
- `--thick` — multi-sheet thick metal from the stackup's copper
  thickness (see below).
- `--cells-per-w / --dx-mm / --pour-mode / --dense-cap` — bridge
  resolution controls. A guard refuses dense models over ~30k DOFs
  (GPU) / 40k (CPU); `--force` overrides.
- `--aspect N` — cells N times longer **along** an axis-aligned
  route than across it. Z0 error is set by the number of cells
  across the trace (about +8.6 % / cells, measured against Cohn:
  +4.9 % at 2, +2.1 % at 4, +1.0 % at 8) and is indifferent to the
  pitch along it (under 0.1 % from 4× to 16×), so `--cells-per-w 4
  --aspect 4` costs what square cells at 2 across cost and
  `--aspect 16` a quarter of that. With `--aspect` the pitch across
  is taken from the trace width as drawn, so the trace is a whole
  number of cells. Refused, with a message, unless 85 % of the
  signal outline runs along one axis (bends and diagonals keep
  square cells). Gate: `validation/reports/p41_width.json`.
- Trace resolution is reported, whatever the grid: `validity` in the
  report carries `cells_across_w` and the expected Z0 bias, and when
  the narrowest trace is not a whole number of cells wide,
  `raster_w_mm` — the two widths it can be drawn at. 0.11 mm on
  `--dx-mm 0.05` is 2.2 cells: drawn 0.10 mm it reads 8 % high,
  drawn 0.15 mm it reads 10 % low, and which one depends on where
  the trace sits on the grid. The CLI warns below 3.5 cells and on
  fractional widths; the KiCad panel shows the same lines.
- `--diff NETP,NETN` (M3.10) — treat two nets as a coupled pair:
  ports pair into stations (nearest P/N cells) and a mixed-mode
  `<name>_mm.sNp` is written alongside ([d1..dK c1..cK] order,
  DD referenced to 100 Ω, CC to 25 Ω). Validated against Cohn's
  exact coupled-stripline odd/even impedances to <1% (p39_diff
  `diff_pair`). `mom.plot --mm` renders SDD/SCC-style labels.
- `--level-pick {deepest,area}` — sandwich layer-group choice;
  `area` picks the group with the most signal copper (`deepest` =
  banked M3.3 default). A group without any copper of the net is
  never picked.
- `--edge` — BLOCKED: the M3.8 edge basis does not compose with
  interior via ports (convicted with numbers in p39_diff
  `edge_product`); the flag exits with the pointer.
- Band sweeps are honest about fit quality (M3.10): a rational
  fit is written only when absweep CONVERGED and the fitted grid
  stays passive (sv ≤ 1.005); otherwise the CLI falls back to
  linear point solves and the report says so (`band_mode`:
  `fit` | `points_fallback`). The report's `validity` block
  carries dx vs λ/20 at f_max and the box modes inside the band
  — they are real resonances of the shielded model.
- `--plot` — render `<name>.png`: Smith chart (S_kk loci,
  constant-R/X grid at the 50 Ω reference) + |S| dB panel.
  Matplotlib-only; standalone use on any Touchstone file:
  `python -m mom.plot a.s2p [b.s2p ...]` (several files overlay,
  e.g. lossless vs `--loss` for the same net). `--sphere` renders
  the hemisphere (3D Smith chart) view instead: the passive disk
  lifted onto the Riemann sphere by inverse stereographic
  projection, impedance + admittance grids combined, loci on the
  dome with shadows on the flat chart (`--elev/--azim` set the
  viewpoint).

## Thick metal on the board path (item 2)

`board_to_mom_ml(thickness_um=...)` (µm value or `"stackup"`):
the routed level becomes TWO face sheets at z and z+t plus two
mid-edge-column sheets (t/3, 2t/3) — the M3.8 model. Port via
barrels are continued THROUGH the metal (stacked span vias), and
the edge columns are stitched to the faces on a coarse grid:
convicted in three steps on the bridge fixture —

| model state | Wheeler shift captured | eps_eff artifact |
|---|---|---|
| sheets only (top face floats) | 11% | +1.6% |
| + port barrel ties | 80% | +1.4% |
| + edge-column stitching | see p38_product.json | see report |

v1 scope: ONE routed level in a reference sandwich, ground-via
ports (splitting the stack renumbers interfaces; span-via remap
is deferred). `thickness_um=None` is bit-identical to the
pre-M3.9 bridge (regression-tested).

Z0 referee on the bridge fixture: L-2L gamma (port-model-free),
then Z0 = the value that lets the symmetric via-port error-box
model (mom.deembed) fit both standards best. Thin control on the
same grid: 0.125% vs Cohn.

## Gauntlet v5 (item 4)

`validation/gen_p38_gauntlet.py` runs the CLI as a subprocess on
the 10 banked solvable nets at the banked 2 GHz and compares
against the p35 GPU Touchstones (gate ≤ 2e-3), plus one lossy run
(item 3: strictly passive, S21 drops). Banked in
`validation/reports/p38_product.json`.
