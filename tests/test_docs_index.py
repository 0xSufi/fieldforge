# SPDX-License-Identifier: Apache-2.0
"""docs/test-index.md stays true: every test file is listed there, every
file it names exists, and test files are named after modules, not
milestones."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = (ROOT / "docs" / "test-index.md").read_text()
FILES = sorted(p.name for p in (ROOT / "tests").glob("test_*.py"))


def test_index_lists_every_test_file():
    missing = [f for f in FILES if f"`{f}`" not in INDEX
               and f"`tests/{f}`" not in INDEX
               and f"`{f}::" not in INDEX]
    assert not missing, f"add to docs/test-index.md: {missing}"


def test_index_names_only_files_that_exist():
    body = INDEX.split("## Shielded MoM", 1)[1]       # skip rename table
    named = set(re.findall(r"`(?:tests/)?(test_[a-z0-9_]+\.py)", body))
    gone = sorted(named - set(FILES))
    assert not gone, f"docs/test-index.md names missing files: {gone}"


def test_no_milestone_named_test_files():
    bad = [f for f in FILES
           if re.fullmatch(r"test_(mom_)?[mp]\d+[a-z_0-9]*\.py", f)]
    assert not bad, f"name tests after the module they test: {bad}"
