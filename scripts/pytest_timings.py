"""Opt-in pytest timings. Only the controller aggregates reports sent by xdist."""

import json
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--timings-file", type=Path, help="Write test phase times as JSON")


def pytest_configure(config):
    path = config.getoption("--timings-file")
    if path and not hasattr(config, "workerinput"):
        config.pluginmanager.register(Timings(path))


class Timings:
    def __init__(self, path):
        self.path = path
        self.workers = 0
        self.nodes = {}

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodeready(self, node):
        self.workers += 1

    def pytest_runtest_logreport(self, report):
        row = self.nodes.setdefault(
            report.nodeid, {"outcome": "incomplete", "seconds": {}}
        )
        if report.failed:
            row["outcome"] = "failed"
        elif report.skipped and row["outcome"] != "failed":
            row["outcome"] = "xfailed" if hasattr(report, "wasxfail") else "skipped"
        elif report.when == "call" and row["outcome"] == "incomplete":
            row["outcome"] = "xpassed" if hasattr(report, "wasxfail") else "passed"

        # A skipped case is useful for accounting, but not for predicting duration.
        if row["outcome"] == "skipped":
            row["seconds"].clear()
        else:
            row["seconds"][report.when] = report.duration

    def pytest_sessionfinish(self, exitstatus):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "exitstatus": int(exitstatus),
                    "xdist_workers": self.workers,
                    "tests": self.nodes,
                }
            )
            + "\n",
            encoding="utf-8",
        )
