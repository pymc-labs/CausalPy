"""Linux CI process measurements for each timed pytest invocation.

Each xdist process writes its own file. Peak RSS is per process, not a
simultaneous total. Numba events include nested compilations and exclude
cache loads. PyTensor's C count covers its module cache only.
"""

import json
import os
import resource
import sys
import time
from pathlib import Path


def pytest_configure(config):
    """Measure the session from configuration through teardown, even on failures."""
    from numba.core import event

    class Compilations(event.Listener):
        count = 0

        def on_start(self, event):
            self.count += 1

        def on_end(self, event):
            pass

    start = time.time()
    listener = Compilations()
    event.register("numba:compile", listener)

    def finish():
        event.unregister("numba:compile", listener)
        # Inspect only an already active cache. Creating one would change the measurement.
        cmodule = sys.modules.get("pytensor.link.c.cmodule")
        cache = getattr(cmodule, "_module_cache", None)
        stats = getattr(cache, "stats", ())
        metrics = {
            "start_unix": start,
            "end_unix": time.time(),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "cpu_count": os.cpu_count(),
            "affinity": sorted(os.sched_getaffinity(0)),
            "threads": {
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMBA_NUM_THREADS",
                )
            },
            "numba_compile_events": listener.count,
            "pytensor_c_compiles": stats[2] if len(stats) == 3 else None,
        }
        path = Path(config.getoption("--timings-file"))
        worker = os.environ.get("PYTEST_XDIST_WORKER", "controller")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(f".{worker}.json").write_text(json.dumps(metrics) + "\n")

    config.add_cleanup(finish)
