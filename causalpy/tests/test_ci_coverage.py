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
"""Regression checks for the coverage gate after parallel test jobs."""

import pytest
from coverage import CoverageData
from coverage.exceptions import DataError

from scripts.combine_ci_coverage import combine


def test_combines_both_sets_of_arcs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for suite, line in [("ordinary", 2), ("correctness", 3)]:
        (tmp_path / suite).mkdir()
        data = CoverageData(basename=f"{suite}/coverage-data")
        data.add_arcs({"model.py": [(1, line)]})
        data.write()
    combine(tmp_path)
    result = CoverageData()
    result.read()
    assert set(result.arcs("model.py")) == {(1, 2), (1, 3)}


@pytest.mark.parametrize(
    ("problem", "expected"),
    [
        ("missing", FileNotFoundError),
        ("corrupt", DataError),
        ("empty", ValueError),
        ("lines", ValueError),
    ],
)
def test_rejects_incomplete_report(tmp_path, monkeypatch, problem, expected):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ordinary").mkdir()
    valid = CoverageData(basename="ordinary/coverage-data")
    valid.add_arcs({"model.py": [(1, 2)]})
    valid.write()
    other = tmp_path / "correctness" / "coverage-data"
    other.parent.mkdir()
    if problem == "lines":
        lines = CoverageData(basename=str(other))
        lines.add_lines({"model.py": [3]})
        lines.write()
    elif problem == "corrupt":
        other.write_bytes(b"invalid")
    elif problem == "empty":
        other.touch()
    with pytest.raises(expected):
        combine(tmp_path)
