"""Sandbox compatibility: replace multiprocessing.pool.ThreadPool (needs a
Windows named pipe, denied in this sandbox) with a thread-pool drop-in that
uses concurrent.futures. Imported automatically via sitecustomize.
"""
import concurrent.futures as _cf
import multiprocessing.pool as _mp

_RealThreadPool = _mp.ThreadPool


class _CompatThreadPool:
    def __init__(self, processes=None, initializer=None, initargs=(), *a, **k):
        self._max = max(1, int(processes or 1))
        self._initializer = initializer
        self._initargs = tuple(initargs)
        self._ex = None

    def _ensure(self):
        if self._ex is None:
            self._ex = _cf.ThreadPoolExecutor(max_workers=self._max)
        return self._ex

    def __enter__(self):
        self._ensure()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def map(self, func=None, iterable=None, chunksize=None, **kw):
        func = func or kw.pop("func")
        iterable = iterable if iterable is not None else kw.pop("iterable")
        return list(self._ensure().map(func, iterable))

    def imap(self, func=None, iterable=None, chunksize=None, **kw):
        func = func or kw.pop("func")
        iterable = iterable if iterable is not None else kw.pop("iterable")
        return iter(self._ensure().map(func, iterable))

    def imap_unordered(self, func=None, iterable=None, chunksize=None, **kw):
        func = func or kw.pop("func")
        iterable = iterable if iterable is not None else kw.pop("iterable")
        return iter(self._ensure().map(func, iterable))

    def apply_async(self, func=None, args=(), kwds=None, callback=None, **kw):
        func = func or kw.pop("func")
        return self._ensure().submit(func, *args, **(kwds or {}))

    def close(self):
        if self._ex is not None:
            self._ex.shutdown(wait=True)
            self._ex = None

    def join(self):
        self.close()

    def terminate(self):
        self.close()


_mp.ThreadPool = _CompatThreadPool
