#   Copyright 2022 - 2026 The PyMC Labs Developers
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
"""Tests for resource-safe documentation notebook selection."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output

from scripts.run_notebooks import runner

REPO_ROOT = Path(__file__).resolve().parents[2]
PRODUCTION_NOTEBOOK_COLLECTIONS = set(runner.NOTEBOOK_COLLECTIONS)


@pytest.fixture
def notebook_collections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Path]:
    gallery = tmp_path / "docs" / "source" / "notebooks"
    knowledgebase = tmp_path / "docs" / "source" / "knowledgebase"
    gallery.mkdir(parents=True)
    knowledgebase.mkdir(parents=True)
    for path in (
        gallery / "alpha-pymc.ipynb",
        gallery / "beta-sklearn.ipynb",
        gallery / "other.ipynb",
        gallery / "pymc-introduction.ipynb",
        gallery / "skipped.ipynb",
        gallery / "sklearn-overview.ipynb",
        knowledgebase / "concepts.ipynb",
    ):
        path.touch()

    collections = {"gallery": gallery, "knowledgebase": knowledgebase}
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(runner, "NOTEBOOK_COLLECTIONS", collections)
    monkeypatch.setattr(runner, "SKIP_NOTEBOOKS", {"gallery/skipped.ipynb"})
    return collections


def test_default_selection_uses_gallery_and_mock_skip_policy(
    notebook_collections: dict[str, Path],
) -> None:
    notebooks = runner.get_notebooks()

    assert [notebook.name for notebook in notebooks] == [
        "alpha-pymc.ipynb",
        "beta-sklearn.ipynb",
        "other.ipynb",
        "pymc-introduction.ipynb",
        "sklearn-overview.ipynb",
    ]


def test_named_knowledgebase_collection_is_discoverable(
    notebook_collections: dict[str, Path],
) -> None:
    notebooks = runner.get_notebooks(collections=["knowledgebase"])

    assert [notebook.name for notebook in notebooks] == ["concepts.ipynb"]


def test_multiple_exact_notebooks_can_cross_collections(
    notebook_collections: dict[str, Path],
) -> None:
    notebooks = runner.get_notebooks(
        notebook_paths=[
            "docs/source/knowledgebase/concepts.ipynb",
            "docs/source/notebooks/alpha-pymc.ipynb",
        ]
    )

    assert notebooks == [
        notebook_collections["knowledgebase"] / "concepts.ipynb",
        notebook_collections["gallery"] / "alpha-pymc.ipynb",
    ]


def test_exact_mock_incompatible_notebook_requires_full_mode(
    notebook_collections: dict[str, Path],
) -> None:
    with pytest.raises(ValueError, match="Use --full"):
        runner.get_notebooks(notebook_paths=["docs/source/notebooks/skipped.ipynb"])

    notebooks = runner.get_notebooks(
        notebook_paths=["docs/source/notebooks/skipped.ipynb"], full=True
    )
    assert [notebook.name for notebook in notebooks] == ["skipped.ipynb"]


def test_collection_full_mode_does_not_bypass_skip_policy(
    notebook_collections: dict[str, Path],
) -> None:
    notebooks = runner.get_notebooks(full=True)

    assert "skipped.ipynb" not in [notebook.name for notebook in notebooks]


def test_exact_notebook_must_be_inside_documentation_collections(
    notebook_collections: dict[str, Path],
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside.ipynb"
    outside.touch()

    with pytest.raises(ValueError, match="outside configured"):
        runner.get_notebooks(notebook_paths=[str(outside)])


def test_pattern_and_exclusion_filters_compose(
    notebook_collections: dict[str, Path],
) -> None:
    notebooks = runner.get_notebooks(pattern="*-pymc.ipynb")
    assert [notebook.name for notebook in notebooks] == ["alpha-pymc.ipynb"]

    notebooks = runner.get_notebooks(exclude_patterns=["pymc"])
    assert [notebook.name for notebook in notebooks] == [
        "beta-sklearn.ipynb",
        "other.ipynb",
        "sklearn-overview.ipynb",
    ]

    notebooks = runner.get_notebooks(exclude_patterns=["pymc", "sklearn"])
    assert [notebook.name for notebook in notebooks] == ["other.ipynb"]


def test_workflow_shards_are_exhaustive_and_non_overlapping(
    notebook_collections: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "test_notebook.yml").read_text()
    )
    notebook_job = workflow["jobs"]["notebooks"]
    strategy = notebook_job["strategy"]
    shards = strategy["matrix"]["shard"]
    assert strategy["matrix"] == {"shard": [1, 2, 3, 4]}
    run_step = next(
        step for step in notebook_job["steps"] if step.get("name") == "Run notebooks"
    )

    assert workflow["concurrency"]["cancel-in-progress"] is True
    assert strategy["fail-fast"] is False
    assert "max-parallel" not in strategy
    assert run_step["env"] == {
        "SHARD": "${{ matrix.shard }}",
        "SHARD_COUNT": "${{ strategy.job-total }}",
    }
    command = shlex.split(run_step["run"])
    assert command[:5] == [
        "uv",
        "run",
        "--no-sync",
        "python",
        "scripts/run_notebooks/runner.py",
    ]
    assert set(notebook_collections) == PRODUCTION_NOTEBOOK_COLLECTIONS

    # The same filename can occur in both collections. Neither file has
    # timing data, and each should join exactly one shard automatically.
    (notebook_collections["gallery"] / "concepts.ipynb").touch()
    expected = [
        notebook_collections["gallery"] / "alpha-pymc.ipynb",
        notebook_collections["gallery"] / "beta-sklearn.ipynb",
        notebook_collections["gallery"] / "concepts.ipynb",
        notebook_collections["gallery"] / "other.ipynb",
        notebook_collections["gallery"] / "pymc-introduction.ipynb",
        notebook_collections["gallery"] / "sklearn-overview.ipynb",
        notebook_collections["knowledgebase"] / "concepts.ipynb",
    ]
    executed: list[Path] = []

    def record_execution(
        path: Path, *, full: bool, timing: runner.NotebookTiming
    ) -> None:
        assert full is False
        assert timing.notebook == path.relative_to(tmp_path).as_posix()
        executed.append(path)

    monkeypatch.setattr(runner, "run_notebook", record_execution)
    for index in shards:
        variables = {
            "$SHARD": str(index),
            "$SHARD_COUNT": str(len(shards)),
            "$RUNNER_TEMP/notebook-timings.jsonl": str(tmp_path / "timings.jsonl"),
        }
        assert runner.main([variables.get(arg, arg) for arg in command[5:]]) == 0
    assert sorted(executed) == sorted(expected)


def test_shards_balance_long_notebooks_and_break_ties_deterministically(
    notebook_collections: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notebooks = runner.get_notebooks(collections=list(notebook_collections))
    *others, second, longest = notebooks
    monkeypatch.setattr(
        runner,
        "SLOW_NOTEBOOK_SECONDS",
        {longest.name: 240, second.name: 150, "deleted.ipynb": 500},
    )
    # All four shorter notebooks fit beside the second-longest one.
    assert runner.select_shard(notebooks, 1, 2) == [longest]
    assert runner.select_shard(notebooks[::-1], 2, 2) == [second, *others]


@pytest.mark.parametrize("index, count", [(0, 4), (5, 4), (1, 0)])
def test_invalid_shard_is_rejected(index: int, count: int) -> None:
    with pytest.raises(ValueError, match="shard index"):
        runner.select_shard([Path("example.ipynb")], index, count)


def test_explicit_notebooks_reject_other_selectors(
    notebook_collections: dict[str, Path],
) -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        runner.get_notebooks(
            collections=["gallery"],
            notebook_paths=["docs/source/notebooks/alpha-pymc.ipynb"],
        )


def test_collection_symlink_cannot_escape_allowed_root(
    notebook_collections: dict[str, Path],
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside.ipynb"
    outside.touch()
    (notebook_collections["gallery"] / "escape.ipynb").symlink_to(outside)

    with pytest.raises(ValueError, match="escapes its configured collection"):
        runner.get_notebooks()


def test_notebook_symlink_cannot_cross_collection_boundary(
    notebook_collections: dict[str, Path],
) -> None:
    cross_collection_link = notebook_collections["gallery"] / "concepts.ipynb"
    cross_collection_link.symlink_to(
        notebook_collections["knowledgebase"] / "concepts.ipynb"
    )

    with pytest.raises(ValueError, match="escapes its configured collection"):
        runner.get_notebooks(collections=["gallery"])

    with pytest.raises(ValueError, match="escapes its configured collection"):
        runner.get_notebooks(notebook_paths=["docs/source/notebooks/concepts.ipynb"])


def test_collection_root_cannot_escape_repository(
    notebook_collections: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (outside / "external.ipynb").touch()
    monkeypatch.setattr(
        runner,
        "NOTEBOOK_COLLECTIONS",
        {**notebook_collections, "gallery": outside},
    )

    with pytest.raises(ValueError, match="root.*outside the repository"):
        runner.get_notebooks()


def test_collection_root_cannot_alias_another_collection(
    notebook_collections: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    linked_collection = tmp_path / "linked-notebooks"
    linked_collection.symlink_to(
        notebook_collections["knowledgebase"], target_is_directory=True
    )
    monkeypatch.setattr(
        runner,
        "NOTEBOOK_COLLECTIONS",
        {**notebook_collections, "gallery": linked_collection},
    )

    with pytest.raises(ValueError, match="root.*cannot be symlinks"):
        runner.get_notebooks()


def test_main_list_mode_never_executes_notebooks(
    notebook_collections: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    executed: list[tuple[Path, bool]] = []
    monkeypatch.setattr(
        runner,
        "run_notebook",
        lambda path, *, full=False: executed.append((path, full)),
    )

    report = tmp_path / "timings.jsonl"
    assert runner.main(["--list", "--timings-file", str(report)]) == 0
    assert executed == []
    assert not report.exists()


def test_notebook_timings_include_failures_and_rank_code_cells(
    notebook_collections: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    failing = notebook_collections["gallery"] / "alpha-pymc.ipynb"
    succeeding = notebook_collections["gallery"] / "beta-sklearn.ipynb"
    report = tmp_path / "timings.jsonl"
    for path, metadata in (
        (failing, {}),
        (succeeding, {"causalpy": {"requires_real_sampling": True}}),
    ):
        runner.write_ipynb(new_notebook(metadata=metadata), str(path))
    originals = [path.read_bytes() for path in (failing, succeeding)]

    executed = new_notebook(
        cells=[
            new_markdown_cell(metadata={"papermill": {"duration": 100}}),
            new_code_cell(),
            *[
                new_code_cell(
                    source="hidden source",
                    outputs=[new_output("stream", text="hidden output")],
                    metadata={"papermill": {"duration": seconds}},
                )
                for seconds in (1, 5, 4, 2, 6, 3)
            ],
        ]
    )
    execution_error = ValueError("cell failed")

    def execute_notebook(*, input_path: str, output_path: None, **kwargs):
        assert output_path is None
        if runner.load_notebook_node(input_path).cells:
            raise execution_error
        return executed

    monkeypatch.setattr(runner.papermill, "execute_notebook", execute_notebook)
    monkeypatch.setattr(runner, "perf_counter", iter([10, 12, 20, 23.25]).__next__)
    with pytest.raises(RuntimeError, match=r"1 notebook\(s\) failed") as error:
        runner.main(
            [
                "--notebook",
                str(failing),
                "--notebook",
                str(succeeding),
                "--timings-file",
                str(report),
            ]
        )

    assert error.value.__cause__ is execution_error
    assert [path.read_bytes() for path in (failing, succeeding)] == originals
    assert [json.loads(line) for line in report.read_text().splitlines()] == [
        {
            "notebook": "docs/source/notebooks/alpha-pymc.ipynb",
            "sampling_mode": "mock",
            "outcome": "failed",
            "elapsed_seconds": 2,
            "slow_cells": [],
        },
        {
            "notebook": "docs/source/notebooks/beta-sklearn.ipynb",
            "sampling_mode": "real",
            "outcome": "passed",
            "elapsed_seconds": 3.25,
            "slow_cells": [
                {"cell_index": index, "elapsed_seconds": seconds}
                for index, seconds in ((6, 6), (3, 5), (4, 4), (7, 3), (5, 2))
            ],
        },
    ]


def test_full_execution_allows_long_silent_cells(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    notebook = tmp_path / "notebook.ipynb"
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        runner.papermill,
        "execute_notebook",
        lambda **kwargs: calls.append(kwargs),
    )

    runner.run_notebook(notebook, full=True)

    assert calls == [
        {
            "input_path": str(notebook),
            "output_path": str(notebook),
            "kernel_name": runner.KERNEL_NAME,
            "progress_bar": True,
            "cwd": notebook.parent,
            "iopub_timeout": runner.IOPUB_TIMEOUT_SECONDS,
            "raise_on_iopub_timeout": False,
        }
    ]


def test_mock_execution_discards_output_and_cleans_temp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    notebook = tmp_path / "notebook.ipynb"
    notebook.write_text(
        '{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}'
    )
    calls: list[dict[str, object]] = []
    temp_paths: list[Path] = []
    injected: list[list[object]] = []

    def execute_notebook(**kwargs: object) -> None:
        temp_path = Path(str(kwargs["input_path"]))
        assert temp_path.exists()
        temp_paths.append(temp_path)
        calls.append(kwargs)

    monkeypatch.setattr(runner.papermill, "execute_notebook", execute_notebook)
    monkeypatch.setattr(
        runner,
        "inject_mock_code",
        lambda cells: injected.append(cells),
    )

    runner.run_notebook(notebook)

    assert len(calls) == 1
    assert calls[0] == {
        "input_path": str(temp_paths[0]),
        "output_path": None,
        "kernel_name": runner.KERNEL_NAME,
        "progress_bar": True,
        "cwd": notebook.parent,
        "iopub_timeout": runner.IOPUB_TIMEOUT_SECONDS,
        "raise_on_iopub_timeout": False,
    }
    assert injected == [[]]
    assert not temp_paths[0].exists()


def test_real_sampling_metadata_avoids_mock_and_discards_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    notebook = tmp_path / "notebook.ipynb"
    notebook.write_text(
        '{"cells": [{"cell_type": "code", "id": "test-cell", '
        '"metadata": {}, "execution_count": 1, "outputs": '
        '[{"output_type": "stream", "name": "stdout", "text": "old"}], '
        '"source": "x = 1"}], "metadata": {"causalpy": '
        '{"requires_real_sampling": true}}, "nbformat": 4, "nbformat_minor": 5}'
    )
    temp_paths: list[Path] = []

    def execute_notebook(**kwargs: object) -> None:
        temp_path = Path(str(kwargs["input_path"]))
        temp_paths.append(temp_path)
        temporary = runner.load_notebook_node(str(temp_path))
        assert len(temporary.cells) == 1
        assert temporary.cells[0].source == "x = 1"
        assert temporary.cells[0].outputs == []
        assert temporary.cells[0].execution_count is None
        assert kwargs["output_path"] is None

    monkeypatch.setattr(runner.papermill, "execute_notebook", execute_notebook)
    monkeypatch.setattr(
        runner,
        "inject_mock_code",
        lambda _: pytest.fail("real-sampling notebook received mock code"),
    )

    runner.run_notebook(notebook)

    assert len(temp_paths) == 1
    assert not temp_paths[0].exists()


def test_kernel_path_prefers_active_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    environment_prefix = tmp_path / "env"
    monkeypatch.setattr(runner.sys, "prefix", str(environment_prefix))
    monkeypatch.setenv("JUPYTER_PATH", "/custom/jupyter")

    runner.configure_kernel_path()

    assert runner.os.environ["JUPYTER_PATH"].split(runner.os.pathsep) == [
        str(environment_prefix / "share" / "jupyter"),
        "/custom/jupyter",
    ]

    runner.configure_kernel_path()
    assert runner.os.environ["JUPYTER_PATH"].split(runner.os.pathsep) == [
        str(environment_prefix / "share" / "jupyter"),
        "/custom/jupyter",
    ]


def test_main_executes_exact_notebooks_serially_and_forwards_full(
    notebook_collections: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[tuple[Path, bool]] = []
    monkeypatch.setattr(
        runner,
        "run_notebook",
        lambda path, *, full=False: executed.append((path, full)),
    )

    assert (
        runner.main(
            [
                "--full",
                "--notebook",
                "docs/source/notebooks/alpha-pymc.ipynb",
                "--notebook",
                "docs/source/knowledgebase/concepts.ipynb",
            ]
        )
        == 0
    )
    assert executed == [
        (notebook_collections["gallery"] / "alpha-pymc.ipynb", True),
        (notebook_collections["knowledgebase"] / "concepts.ipynb", True),
    ]


def test_main_configures_kernel_before_execution(
    notebook_collections: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    environment_prefix = tmp_path / "env"
    expected_kernel_path = str(environment_prefix / "share" / "jupyter")
    observed_kernel_paths: list[str] = []
    monkeypatch.setattr(runner.sys, "prefix", str(environment_prefix))
    monkeypatch.delenv("JUPYTER_PATH", raising=False)
    monkeypatch.setattr(
        runner,
        "run_notebook",
        lambda path, *, full=False: observed_kernel_paths.append(
            runner.os.environ["JUPYTER_PATH"]
        ),
    )

    runner.main(["--notebook", "docs/source/notebooks/alpha-pymc.ipynb"])

    assert observed_kernel_paths == [expected_kernel_path]


def test_main_attempts_all_notebooks_before_reporting_failures(
    notebook_collections: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempted: list[str] = []

    def run_notebook(path: Path, *, full: bool = False) -> None:
        attempted.append(path.name)
        if path.name in {"alpha-pymc.ipynb", "other.ipynb"}:
            raise ValueError("notebook failed")

    monkeypatch.setattr(runner, "run_notebook", run_notebook)

    with pytest.raises(
        RuntimeError,
        match=(
            r"2 notebook\(s\) failed: alpha-pymc.ipynb: ValueError: notebook "
            r"failed; other.ipynb: ValueError: notebook failed"
        ),
    ):
        runner.main([])

    assert attempted == [
        "alpha-pymc.ipynb",
        "beta-sklearn.ipynb",
        "other.ipynb",
        "pymc-introduction.ipynb",
        "sklearn-overview.ipynb",
    ]


def test_main_rejects_empty_selection(
    notebook_collections: dict[str, Path],
) -> None:
    with pytest.raises(ValueError, match="No notebooks matched"):
        runner.main(["--pattern", "does-not-exist-*.ipynb"])


def test_parallel_option_is_not_supported(
    notebook_collections: dict[str, Path],
) -> None:
    with pytest.raises(SystemExit):
        runner.parse_args(["--parallel"])


def test_injected_mock_builds_datatree_groups() -> None:
    injected_path = REPO_ROOT / "scripts" / "run_notebooks" / "injected.py"
    script = f"""
import runpy
from unittest.mock import patch
import numpy as np
import pymc as pm
import xarray as xr
namespace = runpy.run_path({str(injected_path)!r})
with pm.Model() as model:
    x = pm.Normal("x")
    pm.Normal("y", x, 1, observed=[0.0])
    pm.Normal("z", x, 1, observed=[1.0])
    result = namespace["mock_sample"](
        draws=3,
        random_seed=42,
        model=model,
        idata_kwargs={{"log_likelihood": ["y"]}},
    )
assert isinstance(result, xr.DataTree)
assert "posterior" in result
assert "sample_stats" in result
assert "log_likelihood" in result
assert set(result["log_likelihood"].data_vars) == {{"y"}}
assert {{"chain", "draw"}}.issubset(result["log_likelihood"]["y"].dims)
assert "prior" not in result
assert "prior_predictive" not in result
assert result["posterior"]["x"].sizes["draw"] == 100
# arviz-stats refuses multi-chain diagnostics on a single-chain posterior
# (`_mtc_c requires at least 2 chains`), which is what `az.plot_rank_dist` calls.
assert namespace["MOCK_CHAINS"] >= 2
assert result["posterior"]["x"].sizes["chain"] == namespace["MOCK_CHAINS"]
# sample_stats describes the posterior, so its chain count must agree with it.
assert result["sample_stats"]["diverging"].sizes["chain"] == namespace["MOCK_CHAINS"]
assert result["sample_stats"]["diverging"].sizes["draw"] == 100
# Chains must hold distinct draws, otherwise rank diagnostics compare a chain to itself.
assert not result["posterior"]["x"].isel(chain=0).equals(
    result["posterior"]["x"].isel(chain=1)
)

# Exercise the unseeded model-comparison path with the active model, as in
# structural_causal_models.ipynb. Check the per-draw likelihood numerically.
with model, patch.object(pm, "sample_prior_predictive", wraps=pm.sample_prior_predictive) as prior:
    full = pm.sample(draws=150, idata_kwargs={{"log_likelihood": True}})
assert prior.call_args.kwargs["compile_kwargs"] == {{"mode": "FAST_COMPILE"}}
assert set(full["log_likelihood"].data_vars) == {{"y", "z"}}
assert set(full["observed_data"].data_vars) == {{"y", "z"}}
draws = full["posterior"]["x"].values
assert draws.shape == (2, 150)
assert full["sample_stats"]["diverging"].shape == draws.shape
for name, value in (("y", 0.0), ("z", 1.0)):
    expected = -0.5 * ((value - draws)**2 + np.log(2 * np.pi))
    np.testing.assert_allclose(full["log_likelihood"][name].values[..., 0], expected)
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_injected_mock_retries_numba_division_by_zero() -> None:
    injected_path = REPO_ROOT / "scripts" / "run_notebooks" / "injected.py"
    script = f"""
import runpy
import pymc as pm
namespace = runpy.run_path({str(injected_path)!r})
sample_prior_predictive = pm.sample_prior_predictive
calls = []
def flaky_sample_prior_predictive(*args, **kwargs):
    calls.append(kwargs)
    if len(calls) == 1:
        raise ZeroDivisionError("numba prior RNG stream")
    return sample_prior_predictive(*args, **kwargs)
pm.sample_prior_predictive = flaky_sample_prior_predictive
with pm.Model() as model:
    pm.Normal("x")
    namespace["mock_sample"](random_seed=1040, model=model)
assert [call["random_seed"] for call in calls] == [1040, 1040]
assert calls[0].get("compile_kwargs") is None
assert calls[1]["compile_kwargs"] == {{"mode": namespace["FALLBACK_COMPILE_MODE"]}}
calls.clear()
with model:
    try:
        pm.sample(idata_kwargs={{"log_likelihood": True}})
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("A FAST_COMPILE error must not be retried")
assert len(calls) == 1
assert calls[0]["compile_kwargs"] == {{"mode": "FAST_COMPILE"}}
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_injected_mock_does_not_retry_other_errors() -> None:
    injected_path = REPO_ROOT / "scripts" / "run_notebooks" / "injected.py"
    script = f"""
import runpy
import pymc as pm
namespace = runpy.run_path({str(injected_path)!r})
calls = 0
def failing_sample_prior_predictive(*args, **kwargs):
    global calls
    calls += 1
    assert kwargs.get("compile_kwargs") is None
    raise ValueError("model error")
pm.sample_prior_predictive = failing_sample_prior_predictive
with pm.Model() as model:
    pm.Normal("x")
    for seed, request in [(1040, None), (0, True), (None, None), (None, ["y"])]:
        try:
            pm.sample(random_seed=seed, model=model, idata_kwargs={{"log_likelihood": request}})
        except ValueError as error:
            assert str(error) == "model error"
        else:
            raise AssertionError("ValueError was not propagated")
assert calls == 4
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_production_skip_configuration_is_consistent() -> None:
    skip_notebooks = set(
        yaml.safe_load(
            (REPO_ROOT / "scripts" / "run_notebooks" / "skip_notebooks.yml").read_text()
        )
    )
    assert skip_notebooks == {
        "gallery/instrumental-variables-pymc.ipynb",
        "gallery/instrumental-variables-weak-instruments.ipynb",
        "gallery/instrumental-variables-variable-selection-priors.ipynb",
        "gallery/interrupted-time-series-causalpy-vs-causalimpact.ipynb",
    }

    for key in skip_notebooks:
        collection, relative_path = key.split("/", maxsplit=1)
        notebook = runner.NOTEBOOK_COLLECTIONS[collection] / relative_path
        assert notebook.is_file()
        assert notebook.resolve() not in runner.get_notebooks(collections=[collection])
        with pytest.raises(ValueError, match="Use --full"):
            runner.get_notebooks(notebook_paths=[str(notebook)])
        assert runner.get_notebooks(notebook_paths=[str(notebook)], full=True) == [
            notebook.resolve()
        ]


def test_unknown_collection_is_rejected(
    notebook_collections: dict[str, Path],
) -> None:
    with pytest.raises(ValueError, match="Unknown notebook collection"):
        runner.get_notebooks(collections=["unknown"])
