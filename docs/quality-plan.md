# Quality plan — running log

Started 2026-12-16 from the code-quality assessment of `2863cc9`/`9336ec5`
(same tree; the remote history was rewritten for author metadata only).

Five phases, executed in order. Each entry records **what changed**, **what
was verified** (with the numbers), and **what was deferred and why**.

Baseline before any change, dev box (RTX 5070 Ti, KiCad 9 + Xvfb present):

| Command | Result |
|---|---|
| `pytest tests -m "not kicad and not solver"` | 203 passed, 11 skipped (8 two-GPU, 3 cupy) |
| `ruff check --select F mom pyff kicad-plugin` | 17 errors (12 unused imports, 5 unused locals), 1 malformed `# noqa` |
| test files in no CI tier | 6 |

---

## Phase 0 — hygiene

### What changed

- **Tiers select by marker, not by file list.** `pytest.ini` registers six
  tier markers (`mom`, `kicad`, `solver`, `cuda`, `gpu`, `multigpu`) with
  `--strict-markers`. A test with **no** tier marker is in the `unit` tier by
  definition, so a new test file can no longer fall outside CI.
  `tests/conftest.py` fails collection if a test carries two tier markers.
  `ci/run_ci.sh` now runs `pytest -m <expr>` for every tier, local and remote.
- **Orphans adopted.** `test_converge_ladder`, `test_emit_palace`,
  `test_gds_reader`, `test_nf2ff`, `test_p24_extract`, `test_port_sites` had
  no tier; all are CPU-only and now run in `unit`. `test_ffdtd_driver` moved
  from the `cuda` tier to `unit` (it never touched the device).
- **Two KiCad tests were mis-tiered.** `test_site_kind_tagging_and_overlap_guard`
  and `test_raw_only_net_keeps_ports` launch headless KiCad but carried no
  `kicad` marker (they only skipped when the test boards were missing). They
  are now `@needs_kicad @pytest.mark.kicad`.
- `./ci/run_ci.sh all` now includes the `mom` tier (the header always said
  "everything above"; mom was missing from the list).
- Lint: 12 unused imports removed (`ruff --fix`), 5 unused locals removed by
  hand after checking each right-hand side for side effects (none), the
  malformed `# noqa:` prose comment at `pyff/pyff/extract.py:608` reworded.
- `ci/run_ci.sh.tmp` (empty leftover) deleted; `COORDINATION.md` moved to
  `docs/archive/` with a header noting it is historical.
- `.github/workflows/ci.yml`: ruff F-codes + the `unit` and `mom` tiers on
  Python 3.10 and 3.12. GPU/KiCad/openEMS tiers stay on the lab boxes.

### Tier census (233 tests, every one in exactly one tier)

| Tier | Tests | Needs |
|---|---|---|
| unit (no marker) | 86 | nothing beyond the Python deps |
| mom | 72 | scipy; 3 cupy cases skip without a device |
| cuda | 38 | CUDA build of `core/` + a device |
| kicad | 18 | KiCad 9 + Xvfb (+ fetched test boards) |
| gpu | 8 | GPU board-solver gates (minutes of solves) |
| multigpu | 8 | two P2P GPUs |
| solver | 3 | openEMS |

### Verified

Run on the dev box after the changes:

| Command | Result |
|---|---|
| `pytest tests -m "not kicad and not solver"` | **201 passed, 11 skipped** (7m15s) |
| `pytest -m kicad` | **18 passed** (26 s) — includes the 2 re-tiered tests |
| `CUDA_VISIBLE_DEVICES= ./ci/run_ci.sh unit` equivalent | 86 passed (2 s), no device needed |
| `ruff check --select F mom pyff kicad-plugin` | All checks passed |

**Baseline accounting.** The literal baseline filter now reports 201, not
203, because the two KiCad-launching tests gained the `kicad` marker they
should always have had. 201 + 2 = 203: no gate was deleted or weakened, and
both moved tests pass in their proper tier. Same 11 skips as the baseline.
The `solver` tier (3 openEMS gates) was not run in this phase - nothing it
exercises changed.

### Deferred

- The hosted workflow has not run on GitHub (nothing is pushed, per the
  goal). Its dependency list is exercised locally in Phase 1's fresh-venv
  check instead.
- `E741`/`E402` style findings (57) are untouched: single-letter physics
  names and the deliberate late imports are house style, not defects.
- Remote tiers (`cuda-ws3`, `mom-ws3`, `cuda-server`, `server`) were edited
  to use marker expressions but not executed (lab boxes not driven from this
  session). The change is mechanical: the file list became
  `-m 'cuda or multigpu'`, which selects the same files minus the CPU-only
  `test_ffdtd_driver`.

---

## Phase 1 — packaging

### What changed

- **One install.** Root `pyproject.toml` (`fieldforge` 0.1.0) exposes `pyff`,
  `mom` and `fieldforge_gui`. Core deps are numpy, scipy, shapely; extras
  `rf`, `plot`, `gpu`, `kicad`, `gui`, `io`, `dev`. Console scripts
  `fieldforge-mom`, `fieldforge-migrate-cache`, `fieldforge-gui`. Ruff's rule
  set (`F`) now lives there too.
- **`pyff/pyff/` flattened to `pyff/`.** Not cosmetic: with the nested layout
  an editable install is *shadowed* whenever you run from the repo root (the
  outer `pyff/` directory wins as a namespace package and `import pyff.model`
  fails) - and the documented entry point is `python -m mom ...` from the repo
  root. Verified in a scratch project before choosing. After the flatten the
  checkout and the install resolve to the same package. `git mv` kept history.
  The two `core/` lookups that counted parent directories were adjusted
  (`pyff/ffdtd.py`, `pyff/ffdtd_solver.py`).
- **No path injection in the packages.** Removed: the root `conftest.py`
  (its only content was the `sys.path` hack), the hack in `mom/cli.py`, both
  in `kicad-plugin/fieldforge_gui/app.py`, and the redundant one in
  `kicad-plugin/plugin_entry.py` (Python already puts a script's directory on
  the path; the entry point now prints an install hint if `pyff` is missing).
  Tests no longer insert the repo root or `pyff/`.
- **Pickle is off the product path.**
  - Geometry cache -> `pyff/geomcache.py`: versioned JSON
    (`fieldforge-geometry-cache`, `cache_version` 1, optional gzip), each
    entry carrying BoardGeometry's own `schema_version`.
  - Bridge (model) cache -> `mom/modelio.py`: `.npz` read with
    `allow_pickle=False`, `model_version` 1; the model is rebuilt through the
    same `MultiRooftopZ` constructor the bridge uses. The cache key is now a
    hash of canonical JSON instead of pickle bytes.
  - `python -m mom` refuses `.pkl` input with the conversion command.
  - `python -m mom.migrate_cache old.pkl` converts geometry caches and bridged
    models one way. It unpickles through an allowlist (FieldForge model
    classes + numpy array reconstruction), so a foreign pickle is refused,
    not executed.
  - Validation drivers that read or write these caches were moved to the new
    formats (`gen_p33/p34/p35/p36/p38/p39_*`, `gen_coupon_v1`, `p40_*`).
- **One Touchstone module.** `mom/touchstone.py` is the only file writer;
  `pyff.touchstone.write_touchstone` assembles the network and delegates.
  The reader now also takes measured-file dialects (Hz/kHz/MHz/GHz, RI/MA/DB,
  arbitrary wrapping, port count from the `.sNp` suffix) - Phase 4's
  correlation tool needs that.
- Two test files used class-scoped fixtures defined as instance methods,
  which pytest 10 removes; hoisted to module level (same scope, same tests).

### Verified

| Check | Result |
|---|---|
| Fresh venv (`python -m venv`, `pip install -e ".[dev]"`), `pytest` entry script, `CUDA_VISIBLE_DEVICES=` - **unit tier** | **97 passed, 0 skipped** (numpy 2.2.6, scipy 1.15.3, pytest 9.2) |
| same venv - **mom tier** | **82 passed, 3 skipped** (cupy), 4m19s |
| `import pyff, mom, fieldforge_gui` from `/tmp` and from the repo root in that venv | both resolve to the checkout |
| `grep sys.path mom pyff kicad-plugin ci` | no matches |
| Dev box, `pytest tests -m "not kicad and not solver"` | **225 passed, 11 skipped** (14m30s; GPU kernel + board-solver gates included) |
| Dev box, `pytest -m kicad` | 18 passed |
| Cache fidelity on the real banked files (read-only): 10 bridge models, 6 geometry caches (29 geometries) | every one round-trips to an equal object; model files shrink ~1000x (27 MB pickle -> 26 kB npz) |
| `mom.migrate_cache` on a pickle whose `__reduce__` calls `os.system` | refused (`refusing to load posix.system`) |
| Golden gate vs the pre-refactor tree (see Phase 3) | bitwise match |

The fresh venv deliberately used the `pytest` console script, not
`python -m pytest`: the latter puts the working directory on the import path,
which would hide a broken install. Three dev dependencies the unit tier
needs were found this way and added to the `dev` extra (`h5py`, `pyvista`;
`gmsh`/`gdstk` were already listed).

### Deferred / things to know

- **Existing `.pkl` files are not converted for you.** `out/`, `experiments/`
  and `.m34_work/` are untouched by design. Run
  `python -m mom.migrate_cache <file.pkl>` on the geometry caches you still
  use (it writes `<stem>.ffgeo.json.gz` next to them). Old `.bridge_cache/*.pkl`
  files are simply never hit again: the CLI re-bridges once and writes `.npz`.
  That costs one re-rasterization per board (jetson_can: about an hour of CPU,
  once).
- **Lab boxes are not reinstalled.** The remote tiers run `python -m pytest`
  from the rsync'd checkout, which resolves `pyff`/`mom` from the repo root
  after the flatten - no install step was added and none was tested there.
- **Mixed-license distribution.** One wheel now carries Apache-2.0 code
  (`pyff`, `mom`) and the GPL-3.0-or-later panel (`fieldforge_gui`); the
  metadata says `Apache-2.0 AND GPL-3.0-or-later`. The one-way import boundary
  from `docs/licenses.md` is unchanged. If you ever publish wheels and want an
  Apache-only artifact, split the panel into its own distribution - a
  packaging decision, not a code change.
- Validation scripts still insert the repo root / `validation/` on `sys.path`
  so they run standalone on boxes without an install; they are scripts, not
  packages. Tests keep the `validation/` insert for the same reason.
- `validation/reports/*.json` mention old `pyff/pyff/...` paths in banked
  tracebacks. Banked data was left as recorded.

---

## Phase 2 — wire the product

### What changed

- **One request API over three solvers: `pyff/run_request.py`.**
  `RunRequest` (backend `openems | mom | ffdtd`, nets, band, output dir,
  reference layer, diff pair, backend options) -> `run(request, geometry)` ->
  `RunResult` (S-matrix as read back from the Touchstone it wrote, the
  backend report, a `quality` block, `warnings`, mixed-mode data when a pair
  was asked for). `available_backends()` says which solvers this machine can
  run and why not. It takes a `BoardGeometry`, so no KiCad session is needed
  to reach any solver.
- **Each solver got a geometry-level entry point** so the API calls real
  product code, not a copy:
  `pyff.run_board.solve_geometry_openems` + `audit_results`,
  `pyff.run_board_ffdtd.solve_geometry_ffdtd`,
  `mom.cli.build_parser` + `mom.cli.solve_geometry` (the request is turned
  into genuine `python -m mom` flags and parsed by the CLI's own parser).
  The three command-line tools are thin wrappers over those functions.
- **The panel** (`kicad-plugin/fieldforge_gui/app.py`): a solver selector, a
  band-start box and a diff-pair checkbox (both MoM-only and greyed out
  otherwise), and a quality readout under the Run button. Backends the
  machine cannot run are listed with the reason and disabled, not hidden.
  A sparse result (direct point solves) is plotted with markers so it cannot
  be mistaken for a swept curve; a diff pair gets a second mixed-mode plot.
  The Qt-free pieces live in two small modules so they are unit-testable:
  `request.py` (panel state -> `RunRequest`) and `quality.py` (result ->
  the text the user reads).
- **What the readout shows** for every backend: band mode, largest singular
  value (passivity), max |S - S^T| (reciprocity). MoM adds: untrusted-fit
  fallback, grid vs lambda/20, shielded-box resonances inside the band.
  openEMS adds its per-port power-sum audit. Anything out of tolerance is in
  `warnings`; the status line says `clean` or `check warnings`, and a test
  asserts a flagged run is never called clean.
- **Headless driver for the real panel**: `--backend`, `--demo-fmin`,
  `--diff`, `--out`, `--no-3d`, `--quit-when-done` (exit 0 ok / 1 failed /
  2 backend not available). The VTK 3D tab is skipped under Qt's offscreen
  platform, where it aborts the process with an X error no `try` can catch -
  the panel could not be started headless at all before this (true of the
  original code too).
- **`--gpu auto` no longer crashes on a broken GPU stack.** `mom.gpu.gpu_usable()`
  runs one real kernel instead of trusting `import cupy`. Found by the first
  panel run: on this dev box cupy imports fine and then dies with
  `CUDA_ERROR_NO_BINARY_FOR_GPU` (cupy build older than the RTX 5070 Ti), so
  the MoM default path raised a traceback. It now solves on the CPU and says
  why.
- `ci/run_ci.sh`: the unit and kicad tiers now test the panel package, which
  is importable only after `pip install -e .`; they stop with that
  instruction if it is missing (pyff and mom still resolve from the checkout).
- README: solver-backend section, the panel's new controls, known limits,
  and the "next milestones" line that implied VNA data exists.

### Verified

| Check | Result |
|---|---|
| `pytest tests -m "not kicad and not solver"` (dev box) | **243 passed, 11 skipped** (same 8 two-GPU + 3 cupy skips; baseline 203, Phase 1 225) |
| `pytest -m kicad` | **22 passed** (18 + 4 new real-panel runs) |
| `pytest -m solver` | **4 passed** (3 + the openEMS backend run) |
| `ruff check mom pyff kicad-plugin` | clean |
| Golden gate, strict (`validation/gen_golden_mom.py --check`) after the `mom.cli` split | 35/35 arrays **bitwise equal** |
| openEMS runner, original tree vs refactored, fixed step count (`--end-db -200 --max-ts 6000`, coupon_se) | Touchstone **bitwise equal**, report equal, max \|dS\| 0.0 |
| GPU FDTD runner, committed code vs refactored (coupon_se, 6 GHz) | Touchstone **byte-identical**, report equal |
| Real panel, headless, one run per backend on `coupon_se` (`tests/test_gui_panel.py`) | mom / ffdtd / openems each write a Touchstone + report with a quality block; the log states the verdict and repeats every warning |
| `--backend ffdtd` with the GPU hidden (`CUDA_VISIBLE_DEVICES=`) | exits 2, "not available here" - no silent fallback to another solver |
| New unit tests in the fresh venv (no PyQt6, no GPU) | 10 passed |

New tests: `tests/test_run_request.py` (9: request validation, request ->
CLI flags through the real parser, backend probe, quality flags, GPU probe,
and an end-to-end run per backend - mom x3 in the `mom` tier, ffdtd in `gpu`,
openems in `solver`), `tests/test_gui_logic.py` (5, unit),
`tests/test_gui_panel.py` (4, `kicad`).

openEMS is only run-to-run deterministic with a fixed step count: with its
normal energy end criterion the stop step depends on wall-clock timing and two
runs of the *same* code differ. Before/after comparisons of that runner have
to pin `--max-ts`; that is why the check above does.

### Findings (recorded, not fixed here)

These came out of running all three solvers on the same bundled board for the
first time. None is a regression - each was reproduced on the original tree.

- **openEMS auto-ports on `coupon_se` are not calibrated.** Original
  `pyff.run_board`, strict settings: excitation 1 power-sum median 7.2, port
  impedances 57 / 30 ohm, 4 primitives dropped by the engine. The panel used
  to plot this without comment beyond the log; it now shows it as warnings.
  The Z0 gates in `tests/test_openems_gates.py` use hand-built coupons and
  still pass - the problem is the auto-synthesized port sites on this board.
- **GPU FDTD ports are 3-6 % non-passive in band** on the same coupon
  (largest singular value 1.059, max \|S - S^T\| 0.027, original code,
  1.2-6 GHz). Flagged by the readout. On a hand-built 50 ohm microstrip the
  number is 1.048.
- **Both FDTD backends are meaningless below ~0.2 f_max** (singular value
  above 6 at 15 MHz): the Gaussian excitation has no energy there. The files
  still contain those points; the quality block judges 0.2-1.0 f_max only and
  says so. Trimming the file is a product decision left to you.
- **cupy on this dev box cannot run kernels** on the RTX 5070 Ti
  (`CUDA_ERROR_NO_BINARY_FOR_GPU`). MoM therefore solves on the CPU here, and
  the 3 cupy tests have always skipped for this reason, not for lack of a
  GPU. Fix is a cupy build matching the card's CUDA - an environment change,
  not made.
- **Phase 1 side effect, noticed now:** since the Touchstone writers were
  unified, FDTD files carry 10 significant digits (`%.9e`) where scikit-rf
  wrote 17. Max \|dS\| against the original file on the coupon: 4.9e-10
  (-186 dB). MoM files always used this format.

### Deferred / things to know

- **The dev interpreter now has the checkout installed** (`pip install -e .
  --no-deps` into pyenv 3.10.4). The panel tests need `fieldforge_gui`
  importable and the path hacks that used to provide it are gone. Lab boxes
  running the `unit`, `kicad`, `all` or `server` tiers need the same one-time
  step; `cuda-ws3`, `mom-ws3` and `cuda-server` do not.
- MoM options beyond band / points / diff pair (loss, thick metal, roughness,
  Debye, level pick) are reachable through `RunRequest.options` but have no
  panel controls yet. Which of them deserve a control is a UI decision.
- The panel's interactive openEMS run keeps its historical quick settings
  (-30 dB, 60k steps); set `FF_GUI_STRICT=1` for the batch -40 dB run.
- The 3D-fields tab is unchanged and still openEMS-only (it reads the field
  dumps that backend writes).
- Not run: a click-through of the panel on a real display inside KiCad. The
  headless runs drive the same window class through the same button.

---

## Phase 3 — refactor for safety

### Goldens first

`validation/gen_golden_mom.py` banks the outputs of the functions about to be
split; `tests/test_mom_golden.py` compares. The file in
`validation/golden/mom_goldens.npz` was generated by running that script
inside a worktree of `9336ec5` - the tree before any quality-plan change -
twice, with bitwise-identical results.

The first set (banked during Phase 1) turned out to be too thin, and that
was found by measuring rather than assuming: line coverage of the banked
cases showed they executed only **185 of 320** lines of `board_to_mom_ml` -
no via handling at all, no stub descriptors, no pour-as-metal mode, no
mirrored stack, no auto-coarsening. A refactor could have broken any of
those and still "matched the goldens". Cases were added until the targets
are executed almost line for line, then everything was re-banked from the
original tree (the 77 arrays already banked came out unchanged):

| Target | Lines executed by the goldens | Cases |
|---|---|---|
| `mom.board.board_to_mom_ml` | 312 of 320 (rest: defensive `return None`s) | 18 models + 5 error messages |
| `mom.cli.solve_geometry` | all but GPU-on, `--plot` and corrupt-cache lines | 15 CLI runs + 5 error messages |
| `pyff.ffdtd_solver.rasterize_materials` | 203 of 204 | 5 material grids |
| `pyff.board_sim.build_board_simspec` | all | 5 boards x 2 excitations |

179 arrays in all: every metal mask, every model's meta dict, S and Y
matrices, CLI Touchstone data and reports, material grids, mesh lines, and
the message of every rejected input. Two modes: **strict** (numeric arrays to
1e-12, everything else exact - the refactor gate, valid on the box that
banked the file) and **portable** (1e-8 / relative 1e-4, the default in CI,
because another numpy/BLAS build moves S by ~1e-11; corrected 2026-12-17:
much more in the two cases that end in an iteration, see below).

### What changed

| Function | Before | After |
|---|---|---|
| `mom.board.board_to_mom_ml` | 559 lines, 9 closures | 71-line orchestrator over `_frame`, `_plan_stack` (`_classify_layers`, `_pick_group`, `_plan_sandwich`, `_plan_pour_metal`), `_raster_levels`, `_count_floating_pours`, `_place_vias` (`_via_stub`, `_stub_events`), `_place_pad_ports`, `_finalize_ports`, `_thicken`; largest stage 60 lines |
| `mom.cli.main` | 407 lines (parse + solve + report in one function) | `build_parser` (parse), `solve_geometry` 86 lines over `_parse_loss`, `_bridge_model`, `_apply_materials`, `_check_size`, `_select_gpu`, `_Oracle`, `_validity`, `_sweep`, `_write_mixed_mode`, `_write_report` |
| `pyff.ffdtd_solver.rasterize_materials` | 307 lines, 3 closures | 38 lines over `_paint_dielectrics`, `_paint_copper`, `_enforce_clearance`, `_paint_bridges`, `_paint_vias` and one `_MatGrid` record; the duplicated 4x4 supersample block is one method |
| `pyff.board_sim.build_board_simspec` | 164 lines | 43 lines over `_refine_xy`, `_fix_port_lines`, `_z_lines`, `_sim_ports`; the duplicated diagonal-corridor code is one helper |

All four are pure restructuring: same operations in the same order, comments
moved with the code they explain.

- **`tests/test_mom_viastub.py`** (12 tests; the module had none). Eleven pin
  the analytic residual-barrel model against closed forms: coax capacitance
  of a short open stub, antipad shunt C, the quarter-wave pole at 30.5 GHz
  for 1.2 mm of FR-4 that the module docstring quotes, cascade order, loss is
  dissipative, `eps_fn` override, branch additivity, and the two network
  helpers against their open- and short-circuit limits. The twelfth
  re-measures the documented Ka caveat - *why* `--via-stub` defaults to off:
  the solver's one-cell via port carries **52x** the physical barrel
  inductance (899 pH vs 17.3 pH at dx = w/4; the p40 report's 953 pH at
  w/8 was reproduced too), which puts the stub-corrected notch at 41 GHz
  against the FDTD reference's 25.2 GHz. The test fails if either half stops
  being true, so the default cannot drift away from the evidence.
- **Test files are named after modules.** `test_mom_m31..m39` and
  `test_p24_extract` became `test_mom_efie`, `_shielded`, `_multilevel`,
  `_pours`, `_gpu`, `_absweep_deembed`, `_edgebasis`, `_cli` and
  `test_rf_extract`. Function names are unchanged. `docs/test-index.md` maps
  every milestone to where its gates live now, and
  `tests/test_docs_index.py` keeps that page complete and refuses new
  milestone-named files. The status logs keep the old names as history.

### Verified

| Check | Result |
|---|---|
| Strict golden gate after each of the four splits, and at the end | **89/89 numeric arrays bitwise equal** to the `9336ec5` outputs; all masks, meta dicts, reports, mesh specs and error messages identical |
| Same gate through pytest (`FF_GOLDEN_STRICT=1 pytest tests/test_mom_golden.py`) | 6 passed |
| Original tree banked twice | 179/179 arrays identical run to run |
| Imports during banking | checked: every module resolved inside the `9336ec5` worktree, not the installed checkout |
| `pytest tests -m "not kicad and not solver"` | **260 passed, 11 skipped** (baseline 203; same 11 skips) |
| `pytest -m kicad` / `-m solver` | 22 passed / 4 passed |
| `ruff check mom pyff kicad-plugin` | clean |
| Longest function reachable from the panel or `run_request` | 146 lines (`openems_runner._make_ff_msl_port`); the four targets are 86 lines or less |

### Deferred

- **Two functions over 150 lines remain, neither on the product path.**
  `pyff.emit_palace.emit` (255 lines) is the Palace/Gmsh emitter, which
  nothing in the panel, `run_request` or the three solver CLIs calls; its
  solve is still "queued for the lab server". `mom.board.board_to_mom`
  (152 lines) is the original single-level bridge, kept for the M3.2 tests
  and validation drivers; the product uses `board_to_mom_ml`. Splitting
  either needs goldens of its own (Gmsh output for the first).
- The goldens pin *current behavior*, including two things that look like
  defects and were deliberately not changed in a refactoring phase:
  `--dense-cap 0` reaches a `ZeroDivisionError`, and a `BridgeError` from the
  bridge leaves the CLI as a traceback rather than a clean exit message.
- In sandwich mode every pad port becomes a ground via at the *lowest*
  modeled level, so a pad on an upper level over a cell with no lower-level
  metal is silently dropped by the port sanitizer (the `P1` site of the
  `vias` golden case). Recorded as observed behavior; whether it is intended
  for multi-level nets is a question for you.
- Status logs (`docs/p0-status.md`, `docs/p1-status.md`) and banked reports
  keep the old test file names.

---

## Phase 4 — credibility (no VNA available)

### The "+21 % Zdiff" was three different things

The plan called it "the 2 cells/width coarse-width bias behind the +21 %
Zdiff error on NV12_L0L0". Taken apart, on the banked data before anything
was changed:

| | Number | What it is |
|---|---|---|
| Recorded | 102.82 Ω vs the 85 Ω rule, +21 % | **An extraction artifact.** The script read the corridor out of the mixed-mode file, in which every station is terminated - 100 Ω hung across the line three cells from each end - and took a median over four points, of which one sat at the first box mode, one at the half-wave pole (where √(B/C) is 0/0) and one beside it: 142.5, 105.7, 21.4, 99.9 Ω. |
| Same solve, read correctly | **143.3 Ω** | Pad taps open, image impedance at the quarter-wave point. |
| Analytic for that cross-section | **132.0 Ω** | Cohn, zero thickness: 0.11 mm traces, 0.90 mm pitch, 0.2207 mm of ε_r 4.5 to each plane. |
| The solver's real error | **+8.6 %** | 143.3 vs 132.0. This is the coarse-width bias. |

And **85 Ω is not a valid reference for this model.** The board file's
stackup is seven equal 0.186 mm dielectrics; 0.11 mm traces 0.22 mm from
each plane are a 132 Ω pair, so a correct solver must not return 85. The
rule is still recorded in the report, ungated, with that note.
**Decision for you:** either the stackup in the bridge3090 board file is a
placeholder (it looks like one) and needs the fab stack, or these nets are
not 85 Ω pairs. Nothing here can tell which.

### What the +8.6 % is made of

`validation/gen_p41_width.py` rebuilds the cross-section as a synthetic
pair and extracts Zdiff by L-2L, the same way the existing `diff_pair` gate
does (`validation/reports/p41_width.json`):

| Grid | Trace drawn as | DOFs (24 mm) | Zdiff | vs Cohn 131.98 Ω |
|---|---|---|---|---|
| square 0.05 mm, pair at one position | 2 cells, 0.10 mm | 2876 | 143.14 | **+8.45 %** |
| square 0.05 mm, pair moved 0.02 mm | 3 cells, 0.15 mm | 4794 | 118.59 | **−10.15 %** |
| square, 2 cells per width | 2 cells, 0.109 mm | 2630 | 138.39 | +4.85 % |
| 4 across, cells 4× longer along the route | 4 cells, 0.11 mm | 3044 | 134.81 | **+2.14 %** |
| 4 across, 16× | 4 cells | 762 | 134.87 | +2.19 % |
| square, 4 cells per width | 4 cells | 12256 | 135.26 | +2.48 % |
| 8 across, 8× | 8 cells | 6524 | 133.35 | +1.04 % |

Two separate errors:

1. **Width quantization.** Masks sample cell centres, so a trace 2.2 cells
   wide is drawn 2 or 3 cells wide depending on where it sits. Same board,
   same grid, moved 20 µm: Zdiff moves by 19 % of nominal. The real run happened to
   draw 2. This was the larger half of the error and was not known.
2. **Current discretization.** With the width drawn exactly, Z0 still reads
   high by 8.6 % / N for N cells across (N = 2, 4, 8 give 8.9, 8.6, 8.3):
   too few cells cannot carry the edge-peaked current. The pitch *along*
   the trace is irrelevant - 4× to 16× moves Zdiff by 0.04 %.

### What changed

- **`--aspect N`** (`board_to_mom_ml(aspect=N)`, and `options={"aspect": N}`
  through the run-request API): cells N times longer along an axis-aligned
  route than across it. It attacks both errors: the unknowns go across the
  trace, and the pitch across is taken from the width *as drawn*, so the
  trace is a whole number of cells. Refused, with a message and a record in
  the model, unless 85 % of the signal outline runs along one axis.
  Opt-in: the default grid is untouched and the goldens still match bitwise.
- **Every MoM report says how well the trace is resolved.** `validity` gains
  `cells_across_w`, `z0_bias_pct_est`, and `raster_w_mm` when the narrowest
  trace is a fractional number of cells wide. The CLI warns below 3.5 cells
  and on fractional widths; the warnings reach `RunResult` and the panel.
  A user running `--dx-mm 0.05` on this board is now told
  `the 0.11 mm trace is 2.19 cells wide ... modeled 0.10 or 0.15 mm wide
  depending on where it sits`.
- **The real pair, re-solved** on `--cells-per-w 4 --aspect 4`
  (`validation/gen_p39_pairproof.py`, `pair_proof` in `p39_diff.json`):

  | | Grid | DOFs | Zdiff | vs Cohn |
  |---|---|---|---|---|
  | before | square 0.05 mm, 2.2 cells | 7016 | 143.31 Ω | +8.58 % |
  | **after** | 0.0275 × 0.110 mm, 4 cells | 6709 | **135.89 Ω** | **+2.96 %** |

  Gate ≤ 5 % holds. The three quarter-wave-window points span 135.56 to
  136.17 Ω. The synthetic fixture predicted +2.1 % by L-2L; the 0.8 % on top
  is the image-impedance extraction, which a single line length forces
  (a side experiment on the fixture gave the same ~0.9 % offset between the
  two extractions; that run is not banked).
  The script takes `--geom/--out/--before/--no-solve`, so it was run on
  copies without writing into `out/`.
- **`python -m mom.correlate measured.sNp predicted.sNp`**
  (`docs/correlation.md`): any units / format / reference impedance, common
  band, predicted interpolated onto the measured points, |ΔS| p50/p95/max
  overall and per entry, dB error, delay offset per through path, passivity
  and reciprocity of both files, overlay png, optional `--p95-max` gate,
  `--map` for a swapped fixture.

### Two things the tests caught while this was being built

- My first DOF gate said 4-across costs *fewer* unknowns than the square
  0.05 mm grid. It costs 6 % more (7 edges per 0.11 mm against 3 per
  0.05 mm). The gate now says what was measured: at most 1.1×, and the 16×
  grid is the one that is cheaper (0.27×).
- A sweep sparse enough to alias - 300° between solver points - looks
  smooth from the inside, so `mom.correlate` first passed it with no
  warning and a |ΔS| of 1.97 between two *identical* networks. The turn is
  now read off the dense measured data.

### Not done, and why

- **Real VNA correlation is deferred. No board has been built or measured.**
  `mom.correlate` has only ever seen synthetic data; nothing in this
  repository is validated against hardware. `out/coupon_v1/` holds fab
  outputs and predicted `C1…C3.s2p`; the command to run when measurements
  exist is in `docs/correlation.md`. No measured data was fabricated.
- **Bent and diagonal routes still get square cells.** The kernel is a
  uniform grid; `--aspect` cannot help a route with no single direction.
  The general fix is the edge basis, which is still blocked on via ports
  (`edge_product` in `p39_diff.json`). On such nets the report's
  `cells_across_w` and warnings are the mitigation.
- **The default grid can still draw a short trace one cell too wide.** Its
  pitch comes from 2·Area/Perimeter, which reads w/(1 + w/L): a trace 55
  widths long is 4.07 cells wide at `--cells-per-w 4`, drawn 4 or 5. Taking
  the pitch from the drawn width (as `--aspect` does) fixes it, but moves
  every default-grid result slightly and needs a golden re-bank.
  **Decision for you**; the report now flags it when it bites (> 5 % off a
  whole number). *Done 2026-12-23: see "The default MoM grid".*
- `--aspect` is not applied automatically. Making it the default for
  axis-aligned nets would change banked results; same decision.
  *Decided 2026-12-23: it stays opt-in, see "The default MoM grid".*
- The Zdiff recipe is an image impedance from one line length. It carries
  the port discontinuity (about +0.8 % here). A second, longer extract of
  the same pair would allow L-2L on the real board.

### Verified

| Check | Result |
|---|---|
| `validation/gen_p41_width.py` | 8 of 8 gates: 4 across within 5 % of Cohn (+2.14 %), 8 across within 2 % (+1.04 %), error monotone in cells across, long pitch irrelevant, 90° rotation picks the other axis and agrees to 3e-6 |
| Real NV12_L0L0 pair, `gen_p39_pairproof.py` | 135.89 Ω vs Cohn 131.98, **+2.96 %** (gate 5 %); mixed-mode passivity 0.99997, reciprocity 8e-10; 28 min CPU, 48 point solves |
| Same recipe on the previously banked solve | 143.31 Ω, +8.58 % |
| Strict golden gate with the new code in place | 89/89 numeric arrays bitwise equal to the `9336ec5` outputs (four report/meta fields added since are ignored by name; every field that existed must still match) |
| `tests/test_mom_board_grid.py` | 12 passed, incl. the Cohn gate on a 762-unknown grid and a test that the square 0.05 mm grid still misses by 8.5 % |
| `tests/test_mom_correlate.py` | 16 passed, all on synthetic data with known answers |
| `tests/test_validation_pairproof.py` | 7 passed: the recipe returns 132.000 Ω on an ideal 132 Ω pair; the old recipe is off by more than 20 % on the same network |
| New tests in the clean virtualenv from phase 1 | 39 passed |
| `pytest tests -m "not kicad and not solver"` | **296 passed, 11 skipped** (baseline 203 / 11; same 11 skips) |
| `pytest -m kicad` / `-m solver` | 22 passed / 4 passed |
| `ruff check mom pyff kicad-plugin` | clean |

---

## Where this leaves the project

Phases 0 to 4 are committed on `master` (nothing pushed). Against the
baseline at the top of this page:

| | Before | After |
|---|---|---|
| CPU tiers (`not kicad and not solver`) | 203 passed, 11 skipped | 296 passed, 11 skipped |
| Test files outside any CI tier | 6 | 0 (tiers select by marker) |
| `ruff` F-codes in `mom pyff kicad-plugin` | 17 | 0 |
| Install | `sys.path` edits in 3 places | `pip install -e .[dev]` |
| Geometry cache | pickle | versioned JSON / npz, pickle refused on the product path |
| Solvers reachable from the KiCad panel | openEMS | openEMS, MoM, GPU FDTD through one request API |
| Largest product-path function | 559 lines | 146 |
| Refactor safety net | none | 179 banked arrays from the original tree, bitwise |
| NV12_L0L0 Zdiff vs analytic | not measured ("+21 % vs 85 Ω") | +2.96 % vs Cohn, gated |
| Measured-vs-predicted tooling | none | `python -m mom.correlate` (synthetic data only) |

**Still true, and the most important line here:** nothing in this
repository has been compared with a measurement.

Open decisions, all recorded above with their evidence:

1. bridge3090's stackup is seven equal dielectrics, under which the NVHS
   pairs are 132 Ω, not 85 Ω (phase 4).
2. ~~Whether the default MoM grid should take its pitch from the drawn
   width and use `--aspect` on axis-aligned nets~~ - decided 2026-12-23:
   drawn-width pitch yes, automatic `--aspect` no ("The default MoM
   grid").
3. In-band non-passivity of the GPU FDTD path, 3 to 6 % (phase 2).
4. openEMS auto-ports on `coupon_se` are uncalibrated (phase 2).
5. Pad ports on an upper level with no metal below are dropped in sandwich
   mode (phase 3).
6. `--dense-cap 0` and uncaught `BridgeError` tracebacks in the CLI are
   pinned as-is by the goldens (phase 3).

Environment notes: the lab boxes need `pip install -e .` once before the
`unit` / `kicad` tiers (the panel package is imported, not path-injected);
existing `.pkl` caches under `out/` need
`python -m mom.migrate_cache <file>.pkl` before the validation drivers can
read them (they were not touched).

---

## After the push: first hosted CI runs (2026-12-17)

The GitHub workflow from phase 0 had never run until `master` was pushed.
It failed three times, for two reasons the dev box could not show:

1. **No GL on the runner.** `test_emit_palace` errored at setup and VTK
   segfaulted in `test_offscreen_render`, killing the session. The workflow
   now installs the GL libraries and runs under Xvfb; the render test runs in
   a child process, so a dying renderer is a skip.
2. **The portable golden tolerance was wrong for two of the CLI cases.**
   `cli_fit` ends in vector fitting and `cli_spectral` in FGMRES; rounding
   decides where they stop. Same code, same numpy, another OpenBLAS kernel
   (`OPENBLAS_CORETYPE=Haswell`) moves their S by 1.7e-6 and 1.4e-6 on the
   dev box; every other case holds 1e-8. A first fix took its bounds (1e-5)
   from those samples and failed on the next runner. The bounds now come
   from 40 runs per case with rounding-level noise injected: `cli_fit` moves
   by up to 3.2e-6, `cli_spectral` by up to 7.8e-5.
   Because the second bound (3e-4) is too loose to be a solver check, a new
   test supplies one: converged to 1e-10, the spectral solve must land on
   the banked dense solve of the same board within 1e-8 (measured 4e-10).
   The strict gate - the one the refactors were checked with - is unchanged
   and still 89/89 bitwise.

Worth knowing as a user: `--solver spectral` stops at a relative residual of
1e-7, and on this small board that is up to 8e-5 in S and 1.4e-4 in
reciprocity, not 1e-7. Harmless next to the discretization error, but it is
the number to expect when comparing it with `--solver dense`.

---

## GPU FDTD non-passivity (2026-12-17)

Phase 2 recorded the GPU FDTD board path as 3-6 % non-passive in band. The
cause was an absorber that did not absorb, and the S-parameters were wrong
by far more than the passivity number suggested.

**Root cause.** The CPML's CFS term was a fixed `alpha_max = 0.2` per
smallest cell. That is a corner frequency, and on a board mesh (0.035 mm
cells) it sits at 270 GHz. Below its corner the slab stretches space instead
of absorbing. Reflection at normal incidence, solved from the actual
coefficient tables:

| Smallest cell | 1.2 GHz | 3 GHz | 6 GHz | after the fix |
|---|---|---|---|---|
| 0.1 mm | -2.4 dB | -10.4 dB | -24.1 dB | below -92 dB |
| 0.035 mm | -0.3 dB | -1.9 dB | -6.2 dB | below -93 dB |
| 0.005 mm | -0.0 dB | -0.0 dB | -0.2 dB | below -94 dB |

So every board sat in something close to a metal box, more so the finer the
mesh, and its ground plane rang for ~5 ns. The fixed 40000 steps cut that
ring off; the truncation is what showed as non-passivity. Run longer, the
old path looked passive and was more wrong, not less.

**Changes**

- `CpmlParams.for_band(fmax, scale_mm)` puts the corner at 0.05 f_max on any
  mesh; used by `FfdtdBoardSolver` and `DualBoardSolver`.
- The board path adds lambda/12 of air and the 10 absorber cells *outside*
  the board mesh. They used to be taken from inside it, starting 0.12 mm
  from the trace.
- Runs end when the ports have rung down to -70 dB (cap 600000 steps; 1000000 since 2026-12-21).
  `nsteps` is now that cap; a run that hits it carries a warning.

**Numbers** (`validation/gen_p42_fdtd_open.py`, `p42_fdtd_open.json`;
reference = one wavelength of air)

| | 20 mm line: sv, max dS | 40 mm line: sv, max dS |
|---|---|---|
| before | 1.031, 0.072 | 1.051, 0.095 |
| before, run 10x longer | 1.001, 0.194 | 1.005, 0.445 |
| absorber corner fixed only | 1.002, 0.008 | 1.006, 0.017 |
| **now** | **1.0003, < 0.0001** | **1.0006, < 0.0001** |

- `coupon_se`: largest singular value 1.059 -> 0.997; S moved by up to 0.18.
- Against openEMS on the 20 mm line: worst \|S21\| difference 0.73 dB (1.97 dB
  run long) -> 0.28 dB; a false notch at 2.77 GHz is gone. The median did not
  improve (0.06-0.10 dB -> 0.09 dB).
- `tests/test_cpml_params.py` checks the reflection on the CPU, so hosted CI
  guards it.

**Ideas that were tested and wrong**, so nobody repeats them: the half-cell
offset between V and I (real, worth ~0.002); the absorber's position as the
main cause (second order once it absorbs); openEMS sharing the flaw (its
result does not change with an open mesh).

**A gate that had passed for the wrong reason.** The GPU stripline
power-sum test fed the strip against one of two *untied* planes, with the
absorber overlapping the structure; the reflecting box returned the lost
power. With the absorber working it read 0.947. The fixture now has a via
fence and an outside absorber and reads 1.0003; its limits are unchanged.

**Not done**

- Non-reciprocity stayed at 0.013 (lines) / 0.026 (coupon): separate cause,
  fixed next (below).
- **Older banked GPU board reports predate this** (`p12_dod`, `p13`, `p15`,
  `p20`, `p23`, `p24`) and were not re-run. Sealed-box studies (`p22`, `p31`,
  `p32`) never used the absorber. `p40_fdtd_via`, which decides the
  `--via-stub` default, was re-run: notch still 25.24 GHz, S21 within
  0.18 dB (median 0.02), so the banked file stands.
- The dual-GPU path has no ring-down stop: it runs a fixed 40000 steps.
- `pyff/msl_sibc.py` still uses the per-cell default; its conductor-loss
  calibration was made with it.

### Dual GPU, tested on workstation3 (two RTX 3090, no NVLink)

- With the new absorber the dual engine matches the single GPU on the board
  grid to 3e-6 in S for an x or y split, same passivity (1.0003).
- **A z split went to NaN - an older, separate bug**, same with the old
  absorber. Each half built its absorber tables in units of its own smallest
  cell; a z split puts all the fine cells in one half (0.035 mm against
  0.047 mm in the other). `slice_grid_tables` keeps both halves in the whole
  grid's units; the z split now matches to 3e-6 as well. A CPU test covers
  it.
- The return codes of the GPU-to-GPU copies were ignored; they are asserted
  now.
- The dual tests skipped unless the GPUs had direct (P2P) access. It is not
  needed: the driver stages the copy through host memory. They now run on
  any two GPUs: 12 of 12 pass on workstation3, where all of them used to
  skip. Without P2P there is no speed-up on a grid this small (15-18 s
  against 14 s).

---

## GPU FDTD ports measured clear of the feed (2026-12-17)

V and I were sampled two cells (0.3 mm) from the feed column, in its near
field. That made S 1-3 % non-reciprocal and - not known before - **added
about 5-6 ps of delay per port that is not there**, 11 ps per through path.

**Now** (`pyff/port_planes.py`): each port measures at two planes 2.5 and 4
board heights in, only where the rasterized cross-section really is uniform
and never past the next feed, and S is carried back to the same reference
plane as before. The line constants for that come from the two planes.
Ports side by side are one coupled line (L and C matrices).

`validation/gen_p43_port_planes.py` against an ideal line whose eps_eff comes
from the *old* ports' own 40 mm - 20 mm difference, where port effects
cancel:

| | recip | delay error | max dS to 3.5 GHz |
|---|---|---|---|
| 10 mm, before -> now | 0.013 -> 0.002 | 10.5 -> 1.3 ps | 0.23 -> 0.03 |
| 20 mm | 0.013 -> 0.003 | 11.2 -> 0.6 ps | 0.24 -> 0.02 |
| 40 mm | 0.013 -> 0.003 | 11.3 -> 1.3 ps | 0.28 -> 0.05 |
| coupled pair | 0.0058 -> 0.0002 | | |

Worst \|S21\| difference to openEMS on the 20 mm line: 0.28 -> 0.11 dB.
`coupon_se`: recip 0.026 -> 0.007, inside tolerance. `coupon_diff` has only
~1 mm of uniform line at its ports, keeps the near plane and is unchanged
(0.008).

**This changes the phase of GPU results** - not because the reference plane
moved, but because the false delay is gone. Comparing a new file with one
from before 2026-12-17 shows ~11 ps per through path.

**Limits**

- A port without ~1.5 heights of clear line is warned about by name. Between
  that and ~4 heights the plane is closer than ideal: better than before at
  every length tried, but at 4 mm (2.5 heights) max dS to 6 GHz is still 0.17
  (0.36 before).
- More than 8 ports: the kernel holds 16 measuring points, so all ports fall
  back to the near plane, with the warning.

**Found on StickHub, a consequence of the run-length fix.** `/U1D+-` meshes to
36 M cells with 5.3 fs steps; the source pulse alone takes 416000 steps. The
fixed 40000 steps used until now ended before the pulse arrived, so any such
result was meaningless. It now runs for hours instead. The run prints the
minimum step count first, and one that ends before its pulse says its
S-parameters are meaningless. Coarser meshing of such boards: next section.

## Dense boards: the mesh, the pads and the ports (2026-12-17)

The task was StickHub's 36 M cell mesh. The mesh is fixed; StickHub still
cannot be solved, because its pairs have no ground under their ports, and it
is now refused in a second instead of returning nonsense after an hour.

**Mesh.** Guide lines (along diagonals and pour edges) were kept down to a
quarter of the fine cell and piled up. They now keep a full fine cell from
any other line, and no gap is split below 0.33 of it.

| `/U1D+-` | before | now |
|---|---|---|
| cells | 36.0 M | 9.1 M |
| time step | 5.3 fs | 17.4 fs |
| steps for the source pulse | 416000 | 128000 |

Two choices that a comparison with a finer mesh of the same kind got wrong,
and a comparison with a known answer got right:

- Guide lines on a diagonal sit w/6 apart. At w/2 a diagonal trace was
  5.1 ps slower than a straight one of the same length (5.7 mm of diagonal),
  at w/3 3.2 ps, at w/6 1.3 ps. `validation/reports/p44_diagonal.json`.
- The floor is 0.33, not 0.5: 0.5 removes the edge-refinement lines of simple
  boards (max dS of a thin trace 0.012 -> 0.030).

Thin traces were also drawn too wide on a diagonal (184 um for 150; 215 on
the new mesh before the fix), because one coarse cell anywhere in a polygon's bounding box fattened
all of it. Now only coarse cells fatten: 153 um.

**Extraction, all engines.** KiCad returns a pad shape for any layer asked,
so every SMD pad was drawn on every copper layer. On StickHub that shorted
`/U1D+` to `/U1D-`. Pads are now drawn only where KiCad says they are; the
26 copper-overlap warnings are gone, so the "bad board data" verdict on
StickHub in `p1-status.md` was wrong. **Reports made from extracted boards
with SMD parts before this date contain the extra pads and have not been
re-run.** The coupons have no such pads.

**Ports.** The finder gave up after 12 track segments, took the layer from
the wrong end of the net and could slide a port off its trace. 12 of
StickHub's 22 signal ports were on the wrong layer or on no copper.

**Capacitors** to a net that is not modeled were drawn as a metal strip
anyway; one tied `/U1D-` to ground.

**What the first full solve showed.** 4 ports, 55 min: sv 1.07, recip 0.18,
S41 = -116 dB against S14 = -57 dB. Port 2 stands over bare board, port 4
over the pair's other trace: any copper counted as a return, and nothing
checked. Now the return must be another net's copper, under the port and most of
a trace width to each side, and the openEMS and GPU routes refuse a port that has none, by name
(`require_port_returns`).

**Limits**

- No USB pair of StickHub can be solved by either FDTD engine: `/U1D`, `/U3D`
  and `/U4D` have ports without a return, `/U2D` and `/D` are too short.
  Their ground runs beside the trace; that needs a coplanar port, which does
  not exist here.
- So the new mesh is checked on synthetic lines and the coupons, not on a
  dense board with a trustworthy answer.
- The refusal tests the copper at the port only, not whether the plane is
  connected to the other ports' plane.

## Results from before the pad fix (2026-12-20)

Every result banked from an extracted board until 2026-12-17 was solved with
SMD pads drawn on all copper layers. Checked against the pad layers written
in the board files, on the 13 public-board nets and 3 bridge3090 nets: 202
pads on layers they are not on before, 0 now, none missing (counted on
2026-12-17); signal copper overlapping ground on 15 of the 16, on none now.

**MoM, same nets, same 2 GHz, old code and geometry against new**
(`validation/gen_p45_board_rerun.py` -> `reports/p45_board_rerun.json`, run
on the server, CPU):

| net | before | now |
|---|---|---|
| jetson_csi_clk, jetson_csi_d0 | In5: only the phantom pads, \|S11\| 0.99 | the routing on F.Cu / B.Cu, 4 ports |
| hackrf_lna_c1, hackrf_lna_bridged | In2: only the phantom pads, \|S21\| 0.001 | the trace on F.Cu, \|S21\| 0.999 |
| bridge_p (NV12_L0L0_P_A) | 4 ports, \|S21\| 0.62 | 2 ports, 0.95 |
| bridge_clk (NVCLK1_P) | 4 ports (one on a pad that is not there), 0.63 | 2 ports, 0.96 |
| cp_main_cv_a | 4 ports | 3 ports, same layer |
| hackrf_cake_c10, hackrf_marzipan, hackrf_neapolitan | | identical (max dS 0.0000) |
| cp_main_pitch | | max dS 0.033: three of its six ports now sit off their pads (below) |

jetson_can has no new result. On CPU the solve was stopped by a memory
guard at 250 GB after 2 h 13 min, and with `--level-pick area` at 200 GB
after 20 min (server, 2026-12-20). 36.4 mm2 of the net's copper is on
B.Cu; the default pick models In2-In5, which hold 4.8 mm2 of it. The
August result modeled 11.9 mm2 there, 7.1 mm2 of that phantom pads. The
other 11 are passive and reciprocal; nothing here says S is accurate.

So the four gauntlet rows that looked like clean solves of Jetson CSI and
LNA915 were solves of pads. Three more bugs in the MoM bridge had been hidden
by those pads and are fixed (commit e047e75): a layer without the net could
be picked, a trace end could get two ports, a via ending on an empty layer
sat at z = 0.

**bridge3090 NV12_L0L0 pair.** 8 ports -> 4 (the vias). Zdiff is unchanged:
135.89 ohm, +2.96 % against Cohn, on 4310 unknowns instead of 6709 - the
recipe had already opened the taps. What changes is the mixed-mode file and
everything drawn from it: SDD21 -0.1 to -1.3 dB to 6 GHz, where the README
showed -3.5 to -5 dB of a line with 100 ohm hung across each end. README
figures redrawn; the NVCLK1_P heatmap, whose "isolated pad" port was a
phantom, is replaced by one of the pair. `reduce_with_loads` returned ports
in file order when nothing was dropped, which made this proof read 19 to
306 ohm on the new 4-port; fixed.

The bridge3090 copy under `test-boards/3090-NVLink-adapter` (July) fails
KiCad's DRC with real shorts, among them a GND track across NVCLK1_P. These
runs use the August file, which passes with 0 errors.

**MoM on the server** (cupy 14.1, RTX 3090): MoM tier 103 passed with the
GPU path, 100 + 3 GPU skips without. On the dev box cupy has no kernel for
the RTX 5070 Ti, so the GPU path cannot run there at all.

**GPU FDTD, same boards.**

- A port along y had the mesh lines of a port along x (commit 1893070): S
  0.004 off for the same line turned 90 degrees, 3e-5 now. Meshes with
  ports along x only did not change, so p42 to p44 stand.
- hackrf_marzipan, hackrf_neapolitan: sv 1.42 / 1.38, recip 0.72 / 0.66
  (1.17 / 0.33 with the old geometry); p20 lists both as converged. Each
  net is 3.7 mm of pads and track with no straight run, so its ports stay
  at the raw track ends. Two causes, both fixed the same day:
  - the track ends in a 36 um jog onto its pad and the port pointed along
    the jog, across the net. A raw port now points where the track has
    got to after 3 widths.
  - the port's current loop was as wide as the track (0.46 mm) on a pad
    0.55 mm wide and 25 um off centre, so it missed the edges, where the
    current is: \|S21\| 0.89 against \|S12\| 1.10. The loop now spans the
    copper under the port.

  Now sv 1.0000 / 1.0002, recip 0.005 / 0.006, \|S21\| at 2 GHz 0.994 on
  both against the MoM's 0.989 (`reports/p46_short_nets.json`). \|S11\|
  differs more, 0.09 against 0.13. p42, p43 and p44 reproduce to the last
  digit. A synthetic pad 1.5 track widths wide still shows the feed's near
  field: recip 0.008 at 2 GHz, 0.09 at 6 GHz, with the warning.
- bridge3090 pair: ports still at -8 dB after 400000 steps. Stopped; no
  result. Since solved; see the next section.

**Not re-run, and not to be read as results for these boards:** p03 (pad
counts and pictures), p12_cal, p12_dod and the dod_* folders, p20_gauntlet,
p32_ml, p33, p34, p35, p38 gauntlet_v5, p39 `wideband.nvhs_wide`,
`validation/p40_product.json` (the pair to 50 GHz). What they say about the
solvers themselves - GPU against CPU, convergence, passivity - does not
depend on the pads. The synthetic and coupon reports are not affected.

## Copper sheets, and the bridge3090 pair in the GPU FDTD (2026-12-21)

The pair would not ring down. Four causes, each fixed with tests:

- **Cut planes rang.** The 3 mm cutout left 7.4 mm strips of each ground
  plane. Planes cut by the cutout now go on to the grid edge
  (`BoardGeometry.cutout`, schema v6).
- **A via welded both traces to the planes.** Via copper now carries its
  net, and the solver refuses a grid in which two nets are one piece of
  metal.
- **Ports on capacitor pads.** A port now slides off its own net's pad
  onto the track when the track has room (`refine_port_sites`). Nine
  ports on six nets moved by one to five track widths; the MoM re-solve
  of the four nets that touches is in `reports/p45_board_rerun.json`
  (cp_main_pitch max dS 0.033, the others unchanged).
- **Copper was a cell thick to E and not to H** (solver core). A copper
  cell was PEC, and a cell owns the three E edges leaving its lower node:
  Ez in the cell beyond each sheet was pinned, the far row of in-plane
  edges was not, and inner copper layers were 35 um of air across the
  whole board. C up, L not: 3 % of a 1.6 mm core, 23 % of bridge3090's
  0.19 mm layers. Sheets now pin both in-plane edges of every copper cell
  and no Ez (per-component tables in `core/src/yee3d.cu`, no ABI
  change), inner layers are filled with the adjacent prepreg, and the
  layers round a port's trace are meshed from w/6 at its sheet.
- **Ports between two planes** fed against one launched a wave between
  the planes. The planes are now joined behind such a feed
  (`ffdtd_solver._tie_planes`, listed in the report as `plane_ties`).

Striplines against Cohn (`reports/p47_sheets.json`, 35 um copper):

| line | eps_eff (4.5) before / now | Z0 image, now vs Cohn |
|---|---|---|
| w 0.11, h 0.19 | 5.13 / 4.498 | 61.0 vs 63.8 (-4.4 %) |
| w 0.2, h 0.19 | / 4.497 | 45.6 vs 47.8 (-4.6 %) |
| w 0.5, h 0.19 | / 4.505 | 25.6 vs 26.6 (-3.6 %) |
| w 0.5, h 0.8 | / 4.467 | 59.0 vs 60.5 (-2.5 %) |

What is left is the mesh across the strip: its edges sit on mesh lines,
and a PEC edge on a line acts about a third of a cell wider. Corrected
on 2026-12-22 (below).

Microstrip (p43): eps_eff from two lengths 3.567 -> 3.341 against a
static 3.26 (dispersion accounts for the rest), port-plane Z0 51.6-52.3
for Hammerstad-Jensen 51.1, near-plane reciprocity 0.0085 -> 0.001.
The GPU gate that measured Z0 two cells from the feed within 2 % had
passed because the sheet error cancelled the feed's near field; it is 4 %
now, with a 2 % gate added on the line impedance measured clear of the
feed. p42, p44, p46 regenerated, all gates pass; p44's 150 um line reads
68.1 ohm (62.3 before) for 71.8 formula. Every GPU FDTD number on a thin
stackup from before this change is off by the amounts above.

**bridge3090 NV12_L0L0 pair** (`reports/p48_pair_fdtd.json`): rings
down by itself in 677k steps (-72 dB), passive (sv 0.987), Zdiff at the
port planes 127.7 ohm for Cohn 132.0 (-3.2 %). Not reciprocal: 0.061
against the 0.02 gate (0.128 before). The two ports on F.Cu are
microstrip over In1 at the connector end and are not tied; that end is
the likely remainder. SDD21 against the MoM: -0.9 / -0.94 / -0.84 dB at
1.5 / 2 / 3 GHz for -0.61 / -0.46 / -0.74; above 3 GHz the FDTD loses
more (-3.3 dB at 6 GHz for -1.3). So the two solvers agree to about
0.5 dB to 3 GHz and not above it; which is right there is not settled.

Not done: the Debye path gives sheet cells the static eps (lossy runs with
dispersion on; the path itself was broken, fixed 2026-12-23); the dual-GPU path shares the changed core but was not
re-run (workstation3's GPU0 is faulted). The step cap per excitation is
raised from 600000 to 1000000, since this pair needs 677k.


## A port past a via (2026-12-22)

The bridge3090 pair stayed 6 % non-reciprocal (0.061) after the sheet
fix. The fields were not the cause: with the voltage read on each feed
column, the transfer voltages of ports 1 and 2 agree to 0.980 at every
frequency from 1 to 6 GHz. Ruled out on a synthetic F.Cu-via-In2 board,
each reciprocal to 0.002-0.006: a short F.Cu segment, 0.11 mm traces,
lossy dielectric, a coupled pair, connector pads behind the ports, ports
pointing -x or along y, no stitching vias, eight planes with through
vias, a via and stub behind the In2 ports. On the real board, adding 16
GND stitching vias left it at 0.057.

Cut down to its capacitor end, the board was 0.118 non-reciprocal and
not passive (1.085); without the capacitor vias and F.Cu tracks, 0.026.
The two capacitor-end ports sat on In2, 0.39 mm past their vias. The
F.Cu track from pad to via runs at 1 in 12; the port walker wanted 1 in
20 and went on through the via, so the via, the track and both pads
(0.25 mm apart, P to N) hung off the feeds, half cleared.

- **The walker stays on its layer** (`extract._walk`): an axis-aligned
  run there first, then one within 1 in 8 of an axis, and only then
  through a via, as before.
- **The slide off a pad follows the track** (`refine_port_sites`): a
  slide position off the copper is moved back onto the middle of the
  track, a width at most, where the cut across the copper is a bare
  track's. It also sites cp_main_pitch P6, which had "no site with
  reference coverage" (23 um over; its MoM result is unchanged to four
  places).

Only those ports move in the 16 bundled cases. The MoM model of the
pair and of bridge_p is unchanged (its ports are on the vias), so p39
and p45 stand.

**bridge3090 pair, all four ports on F.Cu** (`reports/p48_pair_fdtd.json`):
reciprocal to 0.001, passive (sv 0.981), rung down in 637-756k steps.
It is now the network from connector pad to capacitor pad, both layer
changes included: |SDD11| reaches -2.4 dB at 6 GHz and SDD21 is -0.6 to
-1.4 dB to 3 GHz, -2.7 to -5.0 dB above. The MoM's SDD21 next to it is
the In2 corridor between the vias, not the same network.

No port is on In2 now, so the pair's Zdiff is read by **line probes**
(`run_board_ffdtd.line_probe`, `port_planes.plan_probes`): two passive
planes on each trace, fitted like port planes, nothing put into the
board. On the synthetic unstitched pair they read eps_eff 4.487 (4.5)
and Zdiff 126.9 for Cohn 132.0 (-3.9 %, the strip-edge bias of p47).
On bridge3090, 0.7 mm from the unstitched capacitor vias they read
eps_eff 4.69 and Zdiff 122.9. Moved 4 mm on (planes 3.6 and 5.2 mm from
the vias), eps_eff is right (4.49) but Zdiff is still 122.9 (-6.9 %).
That is not the strip-edge bias alone: the probes read V against In1,
and with no port on In2 nothing ties In1 to In3 near the line (one GND
via, in the cutout, far off), so the two planes carry some of the
pair's return unequally. Zdiff is listed in p48, not gated; the pair's
Zdiff is gated in p39 (MoM, +3.0 %) and thin-layer striplines in p47.
p48 gates reciprocity, passivity and ring-down.

The design itself: no GND via within 4 mm of any of the pair's four
signal vias (the nearest at the connector end is 7 mm away, then 21 mm),
so at each layer change the return current has no short path between
the planes. Worth knowing whatever the solver says.

## Strip edges between mesh lines (2026-12-22)

Every GPU FDTD impedance read 2.5 to 4.6 % low. The mesher gave each
axis-aligned edge of a signal trace its 1/3-2/3 pair (a line a third of
a cell inside, one two thirds outside), and then also a line on the edge
itself: the polygon's bounding line and the port's side lines, both
pinned. The copper's last row of nodes then sat on the edge, which in
FDTD acts a third of a cell wider, and the pair did nothing.

`GridSpec.pin_edges=False` (the GPU FDTD board path) leaves out a
bounding or port-side line wherever the edge has its pair; the feed
plane stays a line. openEMS keeps `pin_edges=True` - its ports and metal
want the box on the grid (its stripline went +3.8 % and its port
mismatched without), and every banked simspec is bitwise unchanged.

Striplines against Cohn (`reports/p47_sheets.json`, gates now two-sided,
3 %):

| line | image Z0 before / now | port-plane Z0 now |
|---|---|---|
| w 0.11, h 0.19 | -4.4 / -1.8 % | -0.5 % |
| w 0.2, h 0.19 | -4.6 / -1.3 % | +0.3 % |
| w 0.5, h 0.19 | -3.6 / +0.2 % | +2.5 % |
| w 0.5, h 0.8 | -2.5 / -0.1 % | +0.8 % |

eps_eff, passivity and reciprocity unchanged. The meshes are smaller:
without a line on the edge the grading around it goes too (the 3 mm
microstrip of the end-to-end test: 651k cells to 413k).

The microstrip end-to-end test had passed against Hammerstad-Jensen's
static Z0 (51.1) at 51.6. Its planes fit over 1.2-6 GHz, where eps_eff
is 3.44 against a static 3.26; carried there by the power-current model
(`analytic.microstrip_z0_dispersed`) the reference is 53.9, and the old
mesh read 4.3 % low - the edge bias had hidden the dispersion. Now 53.2,
-1.2 %; the test gates on the dispersed value.

Not re-run on the new mesh: validation drivers that build their own
simspec (p42, p43, p44) keep `pin_edges=True` and their banked numbers;
the older GPU board reports were already stale (see above).

**bridge3090 pair on the new mesh** (`reports/p48_pair_fdtd.json`): 2.41
Mcells for 4.76, 522 s for 2170. Reciprocal 0.0006, passive (sv 0.980).
Line-probe Zdiff 125.1 (-5.3 % vs Cohn; 122.9 before), still listed,
not gated. The connector-end F.Cu stub is 0.16 mm of uniform line on
this mesh (0.54 before), too short for a second plane: those ports, like
the capacitor-end ones, are measured at their near plane. SDD21 moves by
at most 0.3 dB.

## Stale GPU reports re-run, and what that turned up (2026-12-23)

Every GPU report that solves through the board path was re-run on the
current engine (sheets, absorber, port planes, the edge fix above).

**A thin-trace rule that widened straight runs.** On the diagonal board
of p44 the port planes found 0.13 mm of uniform line instead of 4 mm,
and read 90.8 ohm. A trace thinner than its cells is stamped by 4 x 4
subsamples, so it cannot fall between cell centres; a cell counted as
coarse when its longer side was, and the cells of a straight run are
long along it. With an edge between mesh lines, the cell outside it
holds a third of a cell of trace, and took all of it - only where the
polygon's bounding box went on past the edge, so on a route drawn as
one outline, on the side toward its next bend. Subsamples now go only
along a coarse direction (`_MatGrid.supersample_hits`); the rasterizer
golden is bitwise unchanged. p44: diagonal 70.4 ohm, straight 70.1
(68.1 both before the edge fix, Wheeler 71.8); the diagonal costs 0.21
ps per mm (0.15 on the pinned mesh).

**The Debye path double-counted.** `_make_debye` built the eps_inf,
zero-kappa tables its poles assume and never pushed them, so the poles
came on top of the static eps and loss: a 20 mm stripline in tand 0.02
lost 1.66x the analytic pi f sqrt(er) tand / c. Nothing called it. Now
pushed, and over the resin of copper layers too; both loss models within
25 % of analytic and in phase, gated on the GPU. Still static: the free
component of a sheet cell.

Re-run, gates pass (numbers in the reports):

| report | what moved |
|---|---|
| p42 absorber | cells 651k -> 413k; recip 0.0010 -> 0.0009 |
| p43 port planes | line Z0 52.2 -> 53.2-53.7 (Hammerstad-Jensen dispersed ~53.9) |
| p44 diagonal | as above |
| p46 short nets | cells 1.40M -> 0.73M and 1.40M -> 0.91M; |S11| at 2 GHz 0.097 -> 0.081, |S21| within 0.002; the measuring plane 1.04 heights from the feed (0.42) |
| p47 striplines | as in the section above |
| p48 bridge pair | recip 0.0008, passive 0.980, probe Zdiff 125.1 |
| p23 pad ports | max reflection 0.97 / 0.11 / 0.08 -> 0.024 / 0.055 / 0.084 over the three meshes: small, but it now grows with refinement (`trend: WORSENS`); passes |
| p40 via stub | notch 25.24 -> 27.16 GHz, toward the quarter-wave 30.5: the planes are no longer a cell thick to Ez. The MoM stub-corrected notch is still > 10 GHz above it, so the `--via-stub` decision stands; its test range moves with it |

**Broken, not re-banked:**

- p22 (conductor loss vs Wheeler), p31, p32 (sealed-box MoM twins):
  their SIBC setup predates copper as sheet material. p31/p32 cleared the
  floor copper by the PEC index; with that fixed p31 runs but reads 2.3
  to 6.4 dB above exact TEM where it agreed to 0.9 dB, and p22 sees no
  conductor loss at all (infinite Q). SIBC is used only by these
  instruments - no product path sets `conductor_sigma`. Porting SIBC to
  sheet materials is open work; the banked reports and
  `docs/shielded_mom.md` describe the engine before 2026-12-21.
- p24 (GDS spiral): not converged on either engine - L 15.4 -> 8.3 nH
  between its two meshes now, 3.8 -> 4.4 before; its earlier pass was an
  unconverged value inside the 20 % band.
- Not run: p20 (solves on the NVLink rig over ssh), p13 (dual GPU),
  p12 kernel benchmarks and p15 render demos (own meshes, not the board
  path).

## Conductor loss on sheet copper (2026-12-23)

The SIBC masks were every metal cell. Since copper became sheet material
that took in the row and column past each sheet edge - cells that pin
the one edge they share with the copper (`_sheets`) - so the pin held
both edges there and the damping ran a cell past the copper: strips a
cell wider on two sides. The masks are now `copper_cells` (PEC, or sheet
material of kind 0); the exact pre-sheet masks again on p22 and p31.

- p22 is back to its banked numbers to the digit: alpha / Wheeler 0.996
  and 0.991. The entry above was wrong about it: the lossy cavity was
  fine (ratio 0.972), it was the control that read Q = inf, a cell of
  copper wider, and `round(inf)` that failed.
- p31, p32 (sealed MoM twins): the floor is cleared of any metal, and the
  port's feed cell - the column's first resistor segment since sheets -
  goes into the canonical push. Built the old way (column one cell up, a
  PEC plug under it) the new engine gives the banked p31 S21 to 0.01 dB.
  But the old column's V left out the gap's first cell at the measuring
  plane, a fifth of the 1 mm there. With all of it, p31 reads 0.3 to
  0.7 dB further from MoM and exact TEM: +1.36 dB at 3.5 GHz, so the
  1 dB coupling-band gate fails there (`fdtd_all_pass: false`), within
  it from 4 GHz. Below 3.5 GHz it is the known feed artifact, as before.
  The rest of `p31_shielded.json` is the banked run: re-run on ws3 it
  matched to BLAS rounding, except that the bridge check had no
  extraction artifact there.
- p32: within 2.07 dB of exact TEM in the referee's window (2.59
  before), 2.89 of MoM (2.55); 2x steps move it 0.004 dB, half the cell
  0.52 (0.71). `--2t` and `--hr` rerun those two.
- Port planes on p31 do not help: the strips end open, so the planes sit
  in a standing wave (|S11| ~ -0.05 dB), and the fitted line reads
  eps_eff 2.52 in a 2.2 dielectric.

## The default MoM grid (2026-12-23)

Open decision 2, in two halves.

**The pitch comes from the drawn width** (`298bbf3`). Both bridges took
it from 2·Area/Perimeter, which reads w/(1 + w/L), so a short trace came
out a fraction of a cell wide; and the narrowest-polygon pick compared
2A/P, so a square pad could win over a narrower trace. Now the pitch is
w_drawn / cells-per-w with w_drawn the narrowest rectangle short side,
and every trace is a whole number of cells. Goldens re-banked; the model
cache goes to version 2 (`217cab9`), since the bridge options - the
cache key - did not change.

- p41 (square grid against Cohn): 4.85 -> 4.52 % at 2 cells across,
  2.48 -> 2.15 % at 4, the same as `--aspect 4` (2.14 %).
- p39: the pair is drawn exactly 10 / 6 / 10 cells. Odd-mode Z0 +1.6 %
  (was -0.8 % on the slightly mis-drawn pair), even +0.6 % (+0.9 %).

**`--aspect` stays opt-in.** An automatic 4x on axis-aligned nets (with
square cells kept for boards with vias, an explicit `--dx-mm`, bent
routes, and long cells capped at a twentieth of the band's shortest
wavelength) was built and measured, then left out. It is better for line
impedance at a quarter of the unknowns, and worse for the full S-matrix:
a port sits at its cell's centre, so with cells four times longer the
reference planes move by up to half a long cell, which is phase. Against
a square 16-cells-across reference at 2 GHz, max |S - S_ref|:

| fixture, cells across | square | auto 4x |
|---|---|---|
| thru (`gen_p38` thru_geom), 4 | 0.104 | 0.211 |
| thru, 8 | 0.048 | 0.128 |
| pair (`gen_p39` coupled_geom), 4 | 0.062 | 0.187 |
| pair, 8 | 0.036 | 0.123 |

At equal unknowns against a 24-across reference it still loses: thru
0.073 square at 8 across (712 unknowns) vs 0.091 auto at 16 (728); pair
0.056 (1484) vs 0.060 (1518). p41 did not see this because L-2L removes
the ports. So: `--aspect` for impedance and Zdiff work on narrow
axis-aligned lines, square for S-parameters.

**Pad ports on long cells** (found on the way, fixed). A pad site near a
trace end whose cell centre lies past the end was dropped. On the golden
pair at `--aspect 2` or more all four sites went, and the auto end ports
then landed on one of the two traces: a single-line 2-port, without a
word, and `--diff` failed with "cannot pair: 0 ports". `_port_cell` now
moves such a site to the nearest cell of its own net within one cell.
Square-grid results do not move (strict goldens unchanged).
