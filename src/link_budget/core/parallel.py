"""Shared process execution for independent station jobs."""

from concurrent.futures import as_completed, ProcessPoolExecutor
import logging
import multiprocessing
import os

from threadpoolctl import threadpool_limits

THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')


def _single_threaded_worker():
    """Keep each worker on one core: the pool already uses every core, and
    multithreaded BLAS in each worker oversubscribes them (seen 5x slower).

    Loaded libraries are limited directly; libraries loaded later read the
    environment.
    """
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, '1'))
    threadpool_limits(1)


def run_station_jobs(worker, jobs):
    """Run argument tuples in worker processes and propagate every job failure.

    Workers start from a fork server, not by forking this process: its BLAS threads
    make fork() unsafe (a child can inherit a held lock and deadlock).
    """
    context = multiprocessing.get_context('forkserver')
    with ProcessPoolExecutor(mp_context=context, initializer=_single_threaded_worker) as executor:
        futures = [executor.submit(worker, *arguments) for arguments in jobs]
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                logging.info(result)
