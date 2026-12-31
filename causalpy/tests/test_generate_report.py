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
"""Tests for GenerateReport pipeline step."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import causalpy as cp
from causalpy.checks.base import CheckResult
from causalpy.experiments.interrupted_time_series import InterruptedTimeSeries
from causalpy.pipeline import Pipeline, PipelineContext, PipelineResult, Step
from causalpy.steps.report import GenerateReport

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def its_context(mock_pymc_sample) -> PipelineContext:
    """PipelineContext with a fitted OLS ITS experiment and effect summary."""
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({"t": np.arange(n), "y": np.random.normal(size=n)})
    model = cp.create_causalpy_compatible_class(LinearRegression())
    experiment = InterruptedTimeSeries(
        df, treatment_time=70, formula="y ~ 1 + t", model=model
    ).fit()
    ctx = PipelineContext(data=df)
    ctx.experiment = experiment
    ctx.effect_summary = experiment.effect_summary()
    return ctx


# ---------------------------------------------------------------------------
# GenerateReport tests
# ---------------------------------------------------------------------------


class TestGenerateReport:
    """Tests for the GenerateReport pipeline step."""

    def test_satisfies_step_protocol(self):
        assert isinstance(GenerateReport(), Step)

    def test_run_produces_html(self, its_context):
        step = GenerateReport()
        ctx = step.run(its_context)
        assert isinstance(ctx.report, str)
        assert "<!DOCTYPE html>" in ctx.report
        assert "CausalPy Analysis Report" in ctx.report

    def test_includes_effect_summary(self, its_context):
        step = GenerateReport()
        ctx = step.run(its_context)
        assert "Effect Summary" in ctx.report

    def test_effect_summary_uses_maketables_when_available(
        self, its_context, monkeypatch
    ):
        class FakeTable:
            def make(self, *, type):
                assert type == "html"
                return '<table class="maketables"></table>'

        class FakeMaketables:
            @staticmethod
            def ETable(model):
                return FakeTable()

        monkeypatch.setitem(sys.modules, "maketables", FakeMaketables)
        ctx = GenerateReport(include_plots=False).run(its_context)
        assert 'class="maketables"' in ctx.report

    def test_effect_summary_falls_back_without_experiment(self, its_context):
        its_context.experiment = None
        ctx = GenerateReport(include_plots=False).run(its_context)
        assert "<table" in ctx.report

    def test_excludes_effect_summary_when_disabled(self, its_context):
        step = GenerateReport(include_effect_summary=False)
        ctx = step.run(its_context)
        assert "Effect Summary" not in ctx.report

    def test_includes_sensitivity_results(self, its_context):
        its_context.sensitivity_results = [
            CheckResult(
                check_name="TestCheck",
                passed=True,
                text="All good",
                table=pd.DataFrame({"a": [1]}),
            )
        ]
        step = GenerateReport()
        ctx = step.run(its_context)
        assert "Sensitivity Analysis" in ctx.report
        assert "TestCheck" in ctx.report
        assert "PASS" in ctx.report

    def test_handles_failing_check(self, its_context):
        its_context.sensitivity_results = [
            CheckResult(
                check_name="FailCheck",
                passed=False,
                text="Something wrong",
            )
        ]
        step = GenerateReport()
        ctx = step.run(its_context)
        assert "FAIL" in ctx.report

    def test_handles_informational_check(self, its_context):
        its_context.sensitivity_results = [
            CheckResult(
                check_name="InfoCheck",
                passed=None,
                text="Just info",
            )
        ]
        step = GenerateReport()
        ctx = step.run(its_context)
        assert "INFO" in ctx.report

    def test_handles_empty_context(self):
        ctx = PipelineContext(data=pd.DataFrame({"x": [1]}))
        step = GenerateReport()
        ctx = step.run(ctx)
        assert isinstance(ctx.report, str)
        assert "<!DOCTYPE html>" in ctx.report

    def test_write_to_file(self, its_context, tmp_path):
        output = tmp_path / "report.html"
        step = GenerateReport(output_file=output)
        step.run(its_context)
        assert output.exists()
        content = output.read_text()
        assert "CausalPy Analysis Report" in content

    def test_repr(self):
        step = GenerateReport(include_plots=False)
        assert "include_plots=False" in repr(step)

    def test_validate_always_passes(self):
        ctx = PipelineContext(data=pd.DataFrame({"x": [1]}))
        GenerateReport().validate(ctx)

    def test_includes_check_figures(self, its_context):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        its_context.sensitivity_results = [
            CheckResult(check_name="FigureCheck", passed=True, figures=[fig])
        ]
        ctx = GenerateReport().run(its_context)
        plt.close(fig)

        # The alt text is unique to the check, so it distinguishes the check
        # figure from the experiment plot the report already embedded.
        assert "FigureCheck figure" in ctx.report
        assert "data:image/png;base64," in ctx.report

    def test_excludes_check_figures_when_plots_disabled(self, its_context):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        its_context.sensitivity_results = [
            CheckResult(check_name="FigureCheck", passed=True, figures=[fig])
        ]
        ctx = GenerateReport(include_plots=False).run(its_context)
        plt.close(fig)

        assert "FigureCheck" in ctx.report
        assert "data:image/png;base64," not in ctx.report

    def test_check_figures_are_not_closed(self, its_context):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        its_context.sensitivity_results = [
            CheckResult(check_name="FigureCheck", passed=True, figures=[fig])
        ]
        GenerateReport().run(its_context)

        assert plt.fignum_exists(fig.number)
        plt.close(fig)

    def test_handles_check_figure_rendering_failure(self, its_context):
        class BrokenFigure:
            def savefig(self, *args, **kwargs):
                raise RuntimeError("savefig failed")

        its_context.sensitivity_results = [
            CheckResult(check_name="BrokenCheck", passed=True, figures=[BrokenFigure()])
        ]
        step = GenerateReport(include_plots=True)
        ctx = step.run(its_context)

        assert "BrokenCheck" in ctx.report

    def test_handles_plot_rendering_failure(self, its_context):
        from unittest.mock import patch

        with (
            patch.object(
                type(its_context.experiment),
                "plot",
                side_effect=RuntimeError("plot failed"),
            ),
            pytest.raises(RuntimeError, match="plot failed"),
        ):
            GenerateReport(include_plots=True).run(its_context)

    def test_tolerates_stub_plot_experiments(self, its_context):
        from unittest.mock import patch

        # IV and IPW raise NotImplementedError by design; a report for
        # them must degrade to "no pictures", not crash.
        with patch.object(
            type(its_context.experiment),
            "plot",
            side_effect=NotImplementedError("Plot method not implemented."),
        ):
            ctx = GenerateReport(include_plots=True).run(its_context)

        assert "CausalPy Analysis Report" in ctx.report
        assert "data:image/png;base64," not in ctx.report


def test_ols_html_report_contains_known_relative_effect(mock_pymc_sample):
    """The cited constant-impact OLS fit renders formatted relative effect 20, not 200."""
    df = pd.DataFrame(
        {
            "t": np.arange(30),
            "y": np.concatenate([np.full(20, 5.0), np.full(10, 6.0)]),
        }
    )
    cited = InterruptedTimeSeries(
        df,
        treatment_time=20,
        formula="y ~ 1",
        model=LinearRegression(),
    ).fit()
    stats = cited.effect_summary(relative=True, cumulative=True)
    assert stats.table.loc["cumulative", "relative_mean"] == pytest.approx(20.0)
    assert stats.table.loc["cumulative", "relative_mean"] != pytest.approx(200.0)

    ctx = PipelineContext(data=df)
    ctx.experiment = cited
    ctx.effect_summary = stats
    rendered = GenerateReport(include_plots=False).run(ctx)
    # Prose formats only the average relative change as ``20.00%``. The
    # cumulative cell is the table token ``<td>20.0</td>``; summing per-period
    # percentages emits ``<td>200.0</td>``, which ``20.00%`` does not reject.
    assert "20.00%" in rendered.report
    assert "<td>20.0</td>" in rendered.report
    assert "<td>200.0</td>" not in rendered.report


# ---------------------------------------------------------------------------
# Pipeline integration
# ---------------------------------------------------------------------------


class TestGenerateReportPipelineIntegration:
    """Integration tests for GenerateReport within a full pipeline."""

    def test_full_pipeline(self, mock_pymc_sample):
        np.random.seed(42)
        n = 100
        df = pd.DataFrame({"t": np.arange(n), "y": np.random.normal(size=n)})
        model = cp.create_causalpy_compatible_class(LinearRegression())

        result = Pipeline(
            data=df,
            steps=[
                cp.EstimateEffect(
                    method=InterruptedTimeSeries,
                    treatment_time=70,
                    formula="y ~ 1 + t",
                    model=model,
                ),
                GenerateReport(include_plots=False),
            ],
        ).run()

        assert isinstance(result, PipelineResult)
        assert isinstance(result.report, str)
        assert "Effect Summary" in result.report


# ---------------------------------------------------------------------------
# Standalone generate_report() on BaseExperiment
# ---------------------------------------------------------------------------


class TestStandaloneGenerateReport:
    """Tests for BaseExperiment.generate_report() convenience method."""

    @pytest.fixture
    def experiment(self, mock_pymc_sample):
        """Return a fitted OLS ITS experiment."""
        np.random.seed(42)
        n = 100
        df = pd.DataFrame({"t": np.arange(n), "y": np.random.normal(size=n)})
        model = cp.create_causalpy_compatible_class(LinearRegression())
        return InterruptedTimeSeries(
            df, treatment_time=70, formula="y ~ 1 + t", model=model
        ).fit()

    def test_returns_html_string(self, experiment):
        html = experiment.generate_report(include_plots=False)
        assert isinstance(html, str)
        assert "<!DOCTYPE html>" in html
        assert "CausalPy Analysis Report" in html

    def test_includes_effect_summary_by_default(self, experiment):
        html = experiment.generate_report(include_plots=False)
        assert "Effect Summary" in html

    def test_excludes_effect_summary_when_disabled(self, experiment):
        html = experiment.generate_report(
            include_plots=False, include_effect_summary=False
        )
        assert "Effect Summary" not in html

    def test_writes_to_file(self, experiment, tmp_path):
        path = tmp_path / "report.html"
        html = experiment.generate_report(include_plots=False, output_file=path)
        assert path.exists()
        assert path.read_text() == html

    def test_includes_plots(self, experiment):
        html = experiment.generate_report(include_plots=True)
        assert "data:image/png;base64," in html
