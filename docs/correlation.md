# Measured vs predicted: `mom.correlate`

**Status: no board has been measured.** Every accuracy number in this
repository is solver-vs-analytic or solver-vs-solver. This tool exists so
that the day a VNA file arrives, the comparison is one command; it has
been exercised only on synthetic data (`tests/test_mom_correlate.py`).

```
python -m mom.correlate measured.s2p predicted.s2p \
    [--out DIR] [--name STEM] [--band 0.5:20] [--map 2,1] \
    [--p95-max 0.05] [--no-plot]
```

Writes `<stem>.correlate.json` and `<stem>_overlay.png` next to the
measured file (or in `--out`). Exit code 0: compared, and the gate held
if one was given. 1: `--p95-max` exceeded. 2: the files cannot be
compared (different port counts, no common band, unreadable file).

## What it does

1. Reads both files with the repository's one Touchstone reader: Hz to
   GHz units, RI / MA / dB formats, wrapped lines, any reference
   impedance. Both are put on 50 Ω.
2. Finds the band both files cover (optionally narrowed by `--band`).
3. Interpolates the **predicted** data onto the **measured** frequencies,
   magnitude and unwrapped phase separately. A solver sweep is usually
   the sparse one; interpolating real and imaginary parts would cut the
   chord of every phase rotation.
4. Reports `|ΔS| = |S_measured − S_predicted|` as p50 / p95 / max over all
   entries and per entry, where the maximum is, the p95 dB error per
   entry (only where both are above −40 dB), and for each through path
   the delay offset in ps.
5. Checks passivity (largest singular value ≤ 1.005) and reciprocity
   (max |S − Sᵀ| ≤ 0.01) of **both** files, and says so.
6. Draws reflections, transmissions, the phase of the strongest through
   path, and |ΔS| against frequency. Measured is solid, predicted dashed.

## Reading the result

- **Delay offset first.** A few ps on a through path is an ε_r or length
  error. It makes |ΔS| grow linearly with frequency while the magnitudes
  still overlay; fix the stackup value before judging anything else.
- **`predicted sweep is too sparse`** means the phase turns more than 90°
  between solver points. |ΔS| is then an interpolation artifact. Solve
  more points (`--points`), or a narrower band.
- **`agree much better with ports 1 and 2 exchanged`**: rerun with
  `--map 2,1`. For more ports give the full permutation.
- **Measured data not passive** is usually calibration drift near 0 dB;
  it is reported, not fixed.

## What it does not do

- **No de-embedding.** Connectors, launches and probe pads are in the
  measurement and not in a solver model that starts at the trace. Either
  de-embed the measurement first (TRL or 2x-thru, with the instrument's
  software) or model the launch. The tool compares the two files as they
  are.
- **No fitting.** Nothing is tuned to make the curves meet.
- **No shielded-box correction.** The MoM model is a closed box; its
  report lists the box resonances inside the band
  (`validity.box_modes_in_band_ghz`). An open board does not have them.
  Compare away from those frequencies, or use `--band`.
- **No acceptance threshold is built in.** `--p95-max` is yours to choose
  once a first measurement shows what the fixture repeatability is.

## coupon_v1

`out/coupon_v1/` (not in the repository) holds the fab outputs and the
predicted `.s2p` files (`predicted/C1.s2p` … `C3.s2p`) for the first coupon
panel. When it has been
built and measured:

```
python -m mom.correlate vna/C1.s2p out/coupon_v1/predicted/C1.s2p --out out/coupon_v1/correlation
```

and record the report under `validation/reports/`. Until then this page's
first line stands.
