# -*- coding: utf-8 -*-
"""Linear weight soup: w = (1-a)*base + a*ft (same architecture, same basin)."""
import sys
from pathlib import Path

import torch

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
for p in ("work", "export/relu6", "solution/lib"):
    sys.path.insert(0, str(ROOT / p))
import lite_head  # noqa: E402
import qat_sup  # noqa: E402

lite_head.register()


def load(p):
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    return ck["model"]


def main():
    base = load(ROOT / "export/relu6/qat_sup.pt")
    ft = load(ROOT / "export/relu6/qat_sup_coco5.pt")
    a = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / f"export/relu6/qat_sup_soup{a}.pt"
    sd_b, sd_f = base.state_dict(), ft.state_dict()
    assert sd_b.keys() == sd_f.keys()
    sd = {k: (1.0 - a) * sd_b[k].float() + a * sd_f[k].float() for k in sd_b}
    base.load_state_dict(sd)
    torch.save({"model": base, "train_args": {}, "date": None, "epoch": -1,
                "best_fitness": None, "train_metrics": {}}, str(out))
    print("saved", out, "alpha", a)


if __name__ == "__main__":
    main()