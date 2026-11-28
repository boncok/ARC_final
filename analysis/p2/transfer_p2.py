# -*- coding: utf-8 -*-
"""Chuyen trong so tu model P3-P5 (q_kd2) sang kien truc P2-P4.

Layer 0..16 giong het nhau. Detect cua P3-P5 co 3 muc [P3,P4,P5];
Detect cua P2-P4 co 3 muc [P2,P3,P4] => muc 1,2 nhan duoc trong so tu muc 0,1.
Muc P2 (moi) khoi tao ngau nhien.
"""
import argparse, torch
from pathlib import Path
from ultralytics.nn.tasks import DetectionModel


def unwrap(m):
    """Lay DetectionModel that su tu checkpoint (co the long trong DistillationModel hoac dict)."""
    for _ in range(6):
        if hasattr(m, "yaml"):
            return m
        nxt = None
        if isinstance(m, dict):
            nxt = m.get("ema") or m.get("model")
        else:
            nxt = getattr(m, "student_model", None) or getattr(m, "model", None)
        if nxt is None or nxt is m:
            break
        m = nxt
    raise ValueError(f"cannot locate DetectionModel in {type(m)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    old = unwrap(ck)
    new = DetectionModel(a.yaml, nc=7, verbose=False)

    # map: old layer idx -> new layer idx (0..16 giong nhau)
    remap = {i: i for i in range(17)}
    remap.update({17: 20, 18: 21, 19: 22, 20: 23, 21: 24, 22: 25})  # P3/P4/P5 -> P3/P4
    old_sd, new_sd = old.state_dict(), new.state_dict()
    new_sd = {k: v.clone() for k, v in new_sd.items()}

    hit, miss = 0, []
    for k, v in new_sd.items():
        if not k.startswith("model."):
            continue
        parts = k.split(".")
        li = int(parts[1])
        # Detect head: xu ly rieng ben duoi
        if li == 26 or (li not in remap and li >= 26):
            continue
        if li not in remap:
            continue
        ok = f"model.{remap[li]}." + ".".join(parts[2:])
        if ok in old_sd and old_sd[ok].shape == v.shape:
            new_sd[k] = old_sd[ok].clone()
            hit += 1
        else:
            miss.append(k)

    # ---- Detect head: cv2/cv3 per level ----
    head_map = {1: 0, 2: 1}  # new level -> old level (P2 moi khong co)
    for branch in ("cv2", "cv3"):
        for newlv, oldlv in head_map.items():
            for suffix in ("0.weight", "0.bias", "1.weight", "1.bias", "2.weight", "2.bias"):
                nk = f"model.26.{branch}.{newlv}.{suffix}"
                ok = f"model.23.{branch}.{oldlv}.{suffix}"
                if nk in new_sd and ok in old_sd and old_sd[ok].shape == new_sd[nk].shape:
                    new_sd[nk] = old_sd[ok].clone()
                    hit += 1
    # dfl giong het nhau
    for k, v in list(new_sd.items()):
        if k.startswith("model.26.dfl."):
            ok = k.replace("model.26.", "model.23.")
            if ok in old_sd and old_sd[ok].shape == v.shape:
                new_sd[k] = old_sd[ok].clone()
                hit += 1

    new.load_state_dict(new_sd)
    n = sum(p.numel() for p in new.parameters())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": new}, a.out)
    print(f"transferred {hit} tensors, missed {len(miss)}")
    print(f"saved {a.out} params={n:,}")
    for m in miss[:10]:
        print("  miss:", m)


if __name__ == "__main__":
    main()
