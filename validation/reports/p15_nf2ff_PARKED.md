# Item: NF2FF vs openEMS on the patch case — PARKED (round 2), findings

Gate: patterns within 1 dB on a shared (theta, phi) grid.

## Established this round (P2-hardening session)
- **True patch resonance: 3.3927 GHz** (ring-down FFT on ws3, 60k-step
  broadband drive, cavity probe; top peaks 3.39/3.26/3.53 GHz). Both
  prior twins were driven at an assumed 2.75 GHz — off-peak.
- **ffdtd pattern at f_res** (FaceDumper -> pyff.nf2ff, 50k steps):
  Dmax 6.09 dB at theta 90, phi 90 (+y horizon, feed side) —
  `p15_patch_fres_ffdtd.npz` on ws3:~/fieldforge/. Horizon-dominance at
  resonance still needs independent confirmation (finite-ground edge
  radiation vs a convention bug in far_field).
- **openEMS twin is dead at BOTH 2.75 and 3.393 GHz**: NF2FF Emax
  ~1.2e-12, Dmax -160 dB — an excitation/model defect, NOT frequency.
  Line lumped port (zero cross-section) between the sheets couples
  ~nothing (peak sim energy 5.7e-15); its current probe also reads 0.

## Resume leads (in order)
1. Inspect the et/ht time dumps in scratchpad oems_patch3/ - is there
   ANY field near the port? If not, the excitation never fires.
2. Run the stock openEMS Simple_Patch_Antenna example VERBATIM on this
   box to establish a known-good baseline, then diff our twin against
   it one construction step at a time (grid units? SetGaussExcite vs
   port excite? priority interactions?).
3. Alternative cross-check that avoids lumped ports entirely: drive
   the openEMS model with the same soft point E-source as the ffdtd
   run (Excitation primitive), compare patterns only.
