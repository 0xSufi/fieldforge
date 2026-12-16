# SPDX-License-Identifier: Apache-2.0
"""Tier bookkeeping for ci/run_ci.sh (see pytest.ini).

Every test lands in exactly one CI tier: the one named by its tier
marker, or 'unit' when it has none. Carrying two tier markers would
make a test run twice (or in a tier whose box cannot run it), so
collection fails loudly instead."""
import pytest

TIERS = ("mom", "kicad", "solver", "cuda", "gpu", "multigpu")


def pytest_collection_modifyitems(config, items):
    bad = []
    for item in items:
        tiers = [t for t in TIERS if item.get_closest_marker(t)]
        if len(tiers) > 1:
            bad.append(f"{item.nodeid}: {tiers}")
    if bad:
        raise pytest.UsageError(
            "tests with more than one tier marker:\n  " + "\n  ".join(bad))
