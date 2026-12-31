#   Copyright 2026 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Check the CI-only collection order without starting worker processes."""

from pathlib import Path
from types import SimpleNamespace

from scripts import ci_test_order


def _order(names, workers=4, dist="worksteal"):
    node = SimpleNamespace(
        config=SimpleNamespace(getoption=lambda name: dist),
        workerinput={"workercount": workers},
    )
    ci_test_order.pytest_configure_node(node)
    items = [
        SimpleNamespace(path=Path(f"test_{name}.py"), index=i)
        for i, name in enumerate(names)
    ]
    ci_test_order.pytest_collection_modifyitems(node, items)
    return [item.index for item in items]


def test_early_modules_follow_worksteal_boundaries():
    # 14 items yield initial queue sizes 3, 3, 4, 4.
    names = [
        "a",
        "b",
        "b",
        "c",
        "d",
        "d",
        "instrumental_variable",
        "integration_its_new_timeseries",
        "integration_pymc_examples",
        "placebo_in_time",
        "prior_phase",
        "review_models",
        "timeseries_model_coverage",
        "timeseries_model_coverage",
    ]
    assert _order(names) == [12, 13, 0, 9, 1, 2, 6, 10, 11, 3, 7, 8, 4, 5]
    # The first insertion must wait until both b cases have run.
    names[0] = "b"
    assert _order(names) == [12, 13, 0, 1, 2, 9, 6, 10, 11, 3, 7, 8, 4, 5]


def test_other_schedulers_and_oversized_blocks_keep_collection_order():
    names = list("abcdefgh") + ["timeseries_model_coverage"]
    assert _order(names, workers=2) == list(range(9))
    assert _order(names, dist="load") == list(range(9))
    assert _order(["a"] + ["timeseries_model_coverage"] * 4) == list(range(5))
