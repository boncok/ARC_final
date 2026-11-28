# -*- coding: utf-8 -*-
"""Model soup: trung bình trọng số nhiều checkpoint cùng kiến trúc (cùng dòng fine-tune).
Không phải ensemble — chỉ 1 model, 1 lần suy luận, nên hợp lệ với ràng buộc."""
import argparse, torch
from pathlib import Path


def unwrap(m):
    """Đi xuống tới nn.Module có .yaml (DetectionModel), xử lý cả checkpoint dạng dict."""
    for _ in range(8):
        if isinstance(m, torch.nn.Module) and hasattr(m, "yaml"):
            return m
        if isinstance(m, dict):
            m = m.get("ema") if m.get("ema") is not None else m.get("model")
        else:
            m = getattr(m, "model", None)
        if m is None:
            raise RuntimeError("cannot unwrap checkpoint")
    raise RuntimeError("unwrap too deep")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    a = ap.parse_args()
    ws = a.weights or [1.0] * len(a.ckpts)
    tot = sum(ws)
    ws = [w / tot for w in ws]

    acc, base = None, None
    for ck, w in zip(a.ckpts, ws):
        ck_obj = torch.load(ck, map_location="cpu", weights_only=False)
        net = unwrap(ck_obj)
        sd = net.state_dict()
        if acc is None:
            base = ck_obj
            acc = {k: v.detach().float() * w for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if k in acc and acc[k].shape == v.shape:
                    acc[k] += v.detach().float() * w
        print(f"  + {Path(ck).name} w={w:.3f}")
    base_net = unwrap(base)
    base_net.load_state_dict({k: v.to(next(base_net.parameters()).dtype) for k, v in acc.items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": base_net}, a.out)
    n = sum(p.numel() for p in base_net.parameters())
    print(f"saved {a.out} params={n:,}")


if __name__ == "__main__":
    main()
