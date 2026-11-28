import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ultralytics.data.dataset as D
class FakePool:
    def __init__(self, n, *a, **k): self.ex = ThreadPoolExecutor(n)
    def __enter__(self): return self
    def __exit__(self, *a): self.ex.shutdown(wait=True)
    def imap(self, func=None, iterable=None):
        for r in self.ex.map(func, iterable): yield r
    def close(self): pass
    def join(self): pass
D.ThreadPool = FakePool
ROOT = Path(os.environ.get("PKG_ROOT") or Path(__file__).resolve().parents[2])
DS = ROOT / '01_dataset'
lines = [DS / x for x in (DS / 'train_da2.txt').read_text(encoding='utf-8').splitlines() if x.strip()]
labs = []
for p in lines:
    lab = Path(str(p.parent).replace('/images/','/labels/')) / (p.stem+'.txt')
    if not lab.exists(): lab.write_text('', encoding='utf-8')
    labs.append(str(lab))
ds = D.YOLODataset.__new__(D.YOLODataset)
ds.prefix='train: '; ds.im_files=[str(p) for p in lines]; ds.label_files=labs
ds.use_segments=False; ds.use_keypoints=False; ds.use_obb=False; ds.single_cls=False
ds.data={'names':{0:'bottle',1:'cup',2:'phone',3:'book',4:'mouse',5:'box',6:'toy_car'}}
res = ds.cache_labels(DS / 'train_da2.cache')
print('cache labels', len(res['labels']))
