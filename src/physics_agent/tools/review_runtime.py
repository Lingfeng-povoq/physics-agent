"""Use one BLAS thread where available, including in minimal native environments."""

from contextlib import nullcontext


def limit_blas():
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return nullcontext()
    return threadpool_limits(limits=1, user_api="blas")
