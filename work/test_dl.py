import torch, time
from torch.utils.data import Dataset, DataLoader
class D(Dataset):
    def __init__(s,n): s.n=n
    def __len__(s): return s.n
    def __getitem__(s,i): return torch.ones(4)*i
try:
    dl = DataLoader(D(16), batch_size=4, num_workers=2)
    t=time.time(); out=[b for b in dl]; print("workers ok", time.time()-t, len(out))
except Exception as e:
    print("workers FAIL", type(e).__name__, e)
