# NF2FF vs openEMS — PARKED round 3: baseline-diff table

Gate: patterns within 1 dB at f_res = 3.3927 GHz (measured, ring-down
FFT). ffdtd side DONE at f_res (6.09 dB @ theta 90 phi 90).
openEMS twin: NF2FF fields ~1e-12 at ANY excitation frequency.

## Lead results (P2-fidelity round)
1. et/ht time dumps: NONE WRITTEN (dirs empty - the twin never added a
   field dump box; only the nf2ff recording boxes wrote, capturing
   noise-level fields).
2. Stock baseline: only the MATLAB tutorial ships locally
   (share/openEMS/matlab/Tutorials/Simple_Patch_Antenna.m). Line-level
   diff vs our twin:

| aspect | stock (.m) | our twin | delta |
|---|---|---|---|
| patch/gnd priority | 10 / 10 | 10 / 10 | same |
| port | AddLumpedPort(5, 1, R, [feed 0 0]->[feed 0 h], [0 0 1], true) | AddLumpedPort(1, 50, [fx fy z_patch]->[fx fy z_gnd], 'z', 1.0) | same pattern; ours inverted stackup (patch LOW z) |
| substrate z mesh | EXPLICIT: linspace(0, h, cells+1) added to mesh.z | from ffdtd spec grid (13 cells across gap) | both discretized |
| excite | SetGaussExcite(f0, fc), f0=center fc=20dB corner | SetGaussExcite(f0, 0.6 f0) | comparable |
| sim box | SimBox + AddAirBox margins | spec grid extents | ours tighter |
| boundaries | MUR or PML_8 | PML_8 | same |

No single smoking gun. Remaining hypotheses (test order):
a) Run the stock .m via octave locally for a KNOWN-GOOD result on this
   box (validates the openEMS INSTALL itself - fields 1e-12 could be a
   broken build, never verified here).
b) Python-rebuild the stock example 1:1 (same dims/mesh), NOT our
   geometry - if it also reads ~0, the python binding/install is the
   defect, not our construction.
c) Only then re-derive our twin from the working example one change at
   a time (stackup inversion last - it is the least standard part).
