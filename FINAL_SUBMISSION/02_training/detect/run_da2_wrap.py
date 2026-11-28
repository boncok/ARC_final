import os
import sys, os
from concurrent.futures import ThreadPoolExecutor
import ultralytics.data.dataset as D
import ultralytics.data.base as B
import ultralytics.data.build as BD

class FakePool:
    def __init__(self, n, *a, **k): self.ex = ThreadPoolExecutor(n)
    def __enter__(self): return self
    def __exit__(self, *a): self.ex.shutdown(wait=True)
    def imap(self, func=None, iterable=None):
        for r in self.ex.map(func, iterable): yield r
    def map(self, *a, **k): return list(self.ex.map(*a, **k))
    def close(self): pass
    def join(self): pass

D.ThreadPool = FakePool
B.ThreadPool = FakePool
BD.ThreadPool = FakePool
import multiprocessing.pool
multiprocessing.pool.Pool = FakePool

import runpy
sys.argv = ["train_qat_sup.py"]
runpy.run_path(str(Path(__file__).resolve().parent / "train_qat_sup.py"), run_name="__main__")
