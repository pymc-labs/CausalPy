# Testing CausalPy

Start by naming the failure the test should catch. Prefer an integration test when the failure crosses the experiment, model or result boundary. Use a focused unit test for a calculation or validation rule you can check directly. For a bug fix, reproduce the failure first and keep the regression in [causalpy/tests](../causalpy/tests/).

## How much fitting does the test need?

| What could break? | How to test it |
| --- | --- |
| Building a graph or forwarding options | Inspect the built graph or capture the sampler arguments. Skip the fit if the assertion is already possible. |
| Shapes, coordinates or plotting | Use small inputs and the existing mock sampling fixtures when the values of posterior draws are irrelevant. |
| A refit or a change of input data | Exercise the transition on the same object. Save the original values before mutation and assert what must change and what must stay fixed. |
| Parameter recovery or uncertainty | Use genuine sampling, a known target and a justified tolerance. Check that the posterior is informative enough to detect a wrong estimate. |

**Share a fit only when the checks leave it safe to reuse.** In [test_predict_and_score_input_errors](../causalpy/tests/test_timeseries_model_coverage.py), two invalid predictions fail before mutating the model. The score check runs last. A read-only module fixture can also serve several tests, but each pytest worker can create its own copy. Never rely on another test running first.

**Keep a second fit when it is the point of the test.** [test_iv_refit_warns_and_overwrites](../causalpy/tests/test_prior_phase.py) deep-copies the posterior, refits with a different seed and checks the warning, draw count and changed values. A stale posterior could pass a shape check. Its short, single-chain `sample_kwargs` suit a lifecycle check. For [parameter recovery](../causalpy/tests/test_parameter_recovery.py), preserve the sampling budget and checks on both estimation error and posterior uncertainty.

**Make randomness reproducible.** Repeat the run with fresh instances and the same seed, as in [the placebo reproducibility test](../causalpy/tests/test_placebo_in_time.py). Reusing a fitted object can hide a cached result. The session `rng` advances as tests consume it, so use a fresh seeded generator when exact values matter. For independent data and sampler streams, see [qualification_panels.py](../causalpy/tests/qualification_panels.py).

## Where will the test run?

The [pytest defaults](../pyproject.toml) exclude both `correctness` and `nightly`. Apply markers with `@pytest.mark.correctness` and `@pytest.mark.nightly`. The `slow` and `integration` markers describe a test without changing its schedule.

| Markers | CI schedule | Local command |
| --- | --- | --- |
| Neither | PRs and main, ordinary suite | `uv run make test` |
| `correctness` only | PRs, main and nightly, separate statistical checks | `uv run make test-correctness` |
| `nightly` only | Nightly only | `uv run make test-nightly` |
| Both | Nightly only | `uv run make test-correctness` |

[Nightly CI](../.github/workflows/nightly.yml) reruns **all** correctness tests. To select just the PR correctness cases locally, use `uv run pytest -o addopts='' -m "correctness and not nightly" --no-cov`. Adding `nightly` removes a test from PR checks. Reserve that for genuinely heavy cases and explain which failures would then be caught later.

Markers select tests. They do not control the sampler. The [mock_pymc_sample fixture](../causalpy/tests/conftest.py) has module scope. In a mixed module, request `genuine_pymc_sampling` to restore real sampling for one test, or use `real_pymc_sampling` for a whole module.

Run `uv run make doctest` for all doctests, including the [nightly list](../causalpy/tests/doctest_sampling.py). The doctest plugin mocks MCMC sampling. The [notebook runner](../scripts/run_notebooks/README.md) also mocks sampling by default. Set `metadata.causalpy.requires_real_sampling` to `true` when a notebook depends on fitted estimates.

## Why CI separates the suites

[PR CI](../.github/workflows/ci.yml) runs ordinary tests and statistical checks in parallel and combines their branch coverage per environment. Correctness starts in a fresh PyTensor compilation directory so a restored cache cannot mask a defect.

Ordinary tests can reuse PyTensor C modules and Numba snapshots on exact cache hits. Even a test-only Python change under `causalpy/` can invalidate both. [Broader reuse returned stale code](https://github.com/pymc-labs/CausalPy/issues/1585#issuecomment-8245120514). Only a trusted push to `main` can publish a [validated Numba snapshot](../scripts/validate_numba_cache.py) after coverage checks pass.

Four ordinary workers steal work from each other. A [CI-only plugin](../scripts/ci_test_order.py) starts expensive modules early to reduce idle time at the end. [Notebook jobs](../.github/workflows/test_notebook.yml) balance estimated durations separately. These choices reflect [measured timings](https://github.com/pymc-labs/CausalPy/issues/1585). Recheck timings when the workload changes and keep local test order independent of CI.

## Before opening a PR

- Run the changed test in isolation and with its neighbours using the appropriate markers. Confirm it fails for the intended defect and passes with the fix.
- Check that new fixtures leave no shared mutable state and that statistical assertions still exercise the intended sampler.
- For Python changes, run [the local patch coverage check](../CONTRIBUTING.md#pull-request-checklist) with `uv run make test-patch-cov`. Run marked suites separately.
- For speed changes, compare outcomes, skips and production branch coverage on the same inputs. Separate cold runs from cache hits and queue time from execution. Report elapsed time and runner-minutes so reviewers can judge the trade-off.
