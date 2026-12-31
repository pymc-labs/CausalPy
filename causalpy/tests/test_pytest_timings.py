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
"""Exercise the CI plugin through pytest's serial and distributed reporting hooks."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("workers", [0, 2])
def test_timing_report_keeps_failures_but_no_output_or_skip_time(tmp_path, workers):
    (tmp_path / "test_sample.py").write_text(
        """
import pytest

def test_good():
    print("private output")

def test_skip():
    pytest.skip("private reason")

@pytest.fixture
def broken():
    yield
    assert False, "private teardown"

def test_bad(broken):
    pass
"""
    )
    target = tmp_path / "results" / "probe.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "pytest_timings",
            f"--timings-file={target}",
            "-n",
            str(workers),
            "-q",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "scripts"),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    raw = target.read_text()
    assert "private" not in raw
    data = json.loads(raw)
    assert data["xdist_workers"] == workers
    assert data["exitstatus"] == 1
    nodes = data["tests"]
    assert len(nodes) == 3
    assert nodes["test_sample.py::test_skip"] == {"outcome": "skipped", "seconds": {}}
    assert nodes["test_sample.py::test_bad"]["outcome"] == "failed"
    passed = nodes["test_sample.py::test_good"]
    assert passed["outcome"] == "passed"
    assert set(passed["seconds"]) == {"setup", "call", "teardown"}
    assert min(passed["seconds"].values()) >= 0
