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
