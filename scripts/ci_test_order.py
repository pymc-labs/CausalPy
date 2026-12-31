"""Start expensive test modules early in each of CI's four work-stealing queues."""

import pytest

# Measured together in #1585. Group related fits and leave work stealing enabled.
QUEUE = {
    "test_timeseries_model_coverage.py": 0,
    "test_placebo_in_time.py": 1,
    "test_instrumental_variable.py": 2,
    "test_prior_phase.py": 2,
    "test_review_models.py": 2,
    "test_integration_its_new_timeseries.py": 3,
    "test_integration_pymc_examples.py": 3,
}


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    # xdist resets the distribution option inside workers.
    node.workerinput["ci_test_order"] = (
        node.config.getoption("dist") == "worksteal"
        and node.workerinput["workercount"] == 4
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    if not getattr(config, "workerinput", {}).get("ci_test_order"):
        return

    blocks = [[], [], [], []]
    rest = []
    for item in items:
        queue = QUEUE.get(item.path.name)
        (rest if queue is None else blocks[queue]).append(item)

    ordered = []
    start = 0
    for i, block in enumerate(blocks):
        n = start - len(ordered)
        if not 0 <= n <= len(rest):
            return  # The blocks no longer fit. Keep the original collection.
        # Don't insert a block inside another module's fixtures.
        while 0 < n < len(rest) and rest[n - 1].path == rest[n].path:
            n += 1
        ordered.extend(rest[:n])
        del rest[:n]
        ordered.extend(block)
        # xdist divides the remaining items among the remaining workers.
        start += (len(items) - start) // (4 - i)
    items[:] = ordered + rest
