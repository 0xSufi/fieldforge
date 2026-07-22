# GDS input (Tier-1 chip-land expansion)

`pyff.gds_reader.read_gds(gds_path, layer_map)` turns a GDSII file into
the same `BoardGeometry` the KiCad extractor produces, so everything
downstream — rasterizer (supersampled thin features, via barrels,
clearance erosion), GPU ports, the convergence ladder, SIBC/Debye — is
the identical code path real PCBs use. Zero solver changes.

Validated end-to-end by `validation/gen_p24_gds.py`: a 4.5-turn square
spiral inductor (w=6 µm, s=4 µm, OD 200 µm) over SiO2/Si with an M0
ground plane, solved on the FDTD engine; L extracted from the series
branch by banded least-squares of Im(Z_series) = ωL over 1–8 GHz lands
within 20 % of modified Wheeler (ratio 0.863, `p24_gds.json`,
gate=true) with an SRF above band. Reader round-trip unit tests:
`tests/test_gds_reader.py`.

## The layer map

GDS carries only polygons on `(layer, datatype)` pairs — no stackup, no
nets, no vias. You supply the vertical physics in a JSON **layer map**
(path or dict, second argument to `read_gds`):

```json
{
  "units_per_nm": 1.0,
  "stack": [
    {"name": "M0",  "role": "copper",     "t_um": 1.0, "gds_layer": 4},
    {"name": "SUB", "role": "dielectric", "t_um": 20,  "eps": 11.9,
     "tand": 0.005},
    {"name": "OX1", "role": "dielectric", "t_um": 4.0, "eps": 3.9},
    {"name": "M1",  "role": "copper",     "t_um": 1.0, "gds_layer": 1},
    {"name": "OX2", "role": "dielectric", "t_um": 3.0, "eps": 3.9},
    {"name": "M2",  "role": "copper",     "t_um": 2.0, "gds_layer": 2}
  ],
  "vias": [{"gds_layer": 3, "from": "M1", "to": "M2",
            "drill_um": 2.0, "pad_um": 3.0}],
  "nets": {"1": "SIG", "2": "SIG", "3": "SIG", "4": "GND"}
}
```

Rules:

- **`stack`** is the physical stack written **bottom-up** (matches the
  engine's z-increasing `Stackup` convention). Every entry needs `name`,
  `role` (`copper` | `dielectric`), and `t_um`.
- **Copper** entries take `gds_layer`: polygons on that GDS layer paint
  onto this metal sheet. GDS has no KiCad layer ids, so the reader
  assigns synthetic ids from 100 upward — never reuse 100+ ids in a
  mixed flow.
- **Dielectric** entries take `eps` (default 1.0) and optional `tand`
  (drives the Djordjevic–Sarkar Debye fit exactly as for PCBs).
- **`vias`**: each polygon on `gds_layer` becomes a via at its centroid
  with the given `drill_um`/`pad_um`, spanning `from`→`to` metals. Via
  barrels, antipads and endpoint pads then come from the standard
  rasterizer fidelity rules.
- **`nets`** maps GDS layer number (as a string) → net name; unmapped
  copper defaults to `"SIG"`. Net-aware clearance erosion and port
  wiring use these names.
- **`units_per_nm`** (optional) scales on top of the GDS file's own
  unit record; leave at 1.0 for standard 1 µm-unit / 1 nm-precision
  libraries.

## Extraction pitfall (why the gate fits a band)

At 1 GHz a 200 µm spiral is electrically minuscule (ωL/2Z0 ≈ 3·10⁻⁴):
a single-point Im(−1/Y12)/ω divide amplifies DFT noise into garbage
(first attempt read −319 nH). `pyff.rf_extract.series_branch_L` is
analytically exact (`tests/test_p24_extract.py` recovers +5.00 nH), but
gates must fit Im(Z_series) = ωL over the band **below the first
sign flip** (the SRF), as `gen_p24_gds.py` does.

## Meshing gotcha

Chip-scale z-lines (µm sheets) plus board-scale rounding easily produce
near-duplicate mesh lines that survive float `np.unique`, collapsing dt
and exploding the transit-time budget. Dedup grid lines with a
tolerance (round to 0.01 µm, drop diffs ≤ 1e-5 mm) — see `lines()` in
`gen_p24_gds.py`; `audit_time_budget` now hard-errors above 5 M needed
steps instead of letting a degenerate grid through.
