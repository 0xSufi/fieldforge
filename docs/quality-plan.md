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
