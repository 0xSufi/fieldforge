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
because another numpy/BLAS build moves S by ~1e-11).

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
