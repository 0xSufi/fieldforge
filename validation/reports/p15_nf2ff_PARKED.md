# Item 6 (NF2FF vs openEMS) — PARKED, findings so far

Goal gate: ffdtd NF2FF within 1 dB of openEMS on the patch case.

- ffdtd side DONE: `p15_patch_lobes_ffdtd.npz` (D max 6.25 dB @ theta 90,
  phi 270 — the horizon peak itself deserves a second look).
- openEMS twin take 1: lumped port spanned 0.25 mm of the 1.6 mm gap →
  Dmax −327 dB (zero fields). Take 2 (full-gap port, scratchpad
  `oems_patch_nf2ff2.py`): sim runs and rings down, but total energy only
  ~5.7e-15 and NF2FF E_norm ~1.5e-12 with Dmax = nan — the excitation
  barely couples. Port current probe reads 0 (zero-cross-section line
  port), so S-params are unusable either way.
- Leading suspect: f0 = 2.75 GHz is NOT the patch resonance (assumed,
  never verified). Both the ffdtd faces DFT and the openEMS excite were
  driven at that assumption. Next session: find the actual resonance
  (ring-down FFT of the ffdtd run, or openEMS port impedance sweep with
  a finite-footprint feed), re-run BOTH sides at that frequency, then
  compare patterns on the shared (theta, phi) grid in the npz files.
- Cached openEMS run + NF2FF dumps: scratchpad `oems_patch2/`
  (re-analysis without re-running FDTD works — see
  `oems_nf2ff_calc.log`).
