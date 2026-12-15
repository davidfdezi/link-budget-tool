"""Station jobs run in single-threaded worker processes and surface failures."""
import pytest
from threadpoolctl import threadpool_info

from link_budget.core.parallel import run_station_jobs


def blas_threads_must_be(expected):
    import numpy  # noqa: F401  Loads the BLAS whose threads are checked
    threads = {pool['num_threads'] for pool in threadpool_info()}
    if threads != {expected}:
        raise RuntimeError(f'worker threads {threads}')


def test_workers_do_not_oversubscribe_cores_and_failures_propagate():
    run_station_jobs(blas_threads_must_be, [(1,)]*4)
    with pytest.raises(RuntimeError, match='worker threads'):
        run_station_jobs(blas_threads_must_be, [(2,)])
