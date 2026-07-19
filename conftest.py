# SPDX-License-Identifier: Apache-2.0
"""Repo-root pytest config: make pyff importable without install."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "pyff"))
