# -*- coding: utf-8 -*-
"""Transfer q_kd2 (P3-P5, 24 layer) -> yolo11 P2-P4 (27 layer), anh xa NGU NGHIA tung layer.

Anh xa:
  backbone+neck 0..16  -> giong het (2 yaml trung nhau o doan nay)
  new 22 (C3k2[256] P3)  <- old 16 (C3k2[256] P3)
  new 25 (C3k2[512] P4)  <- old 19 (C3k2[512] P4)
  new 19 (Conv 48)       -> random (nhanh P2 moi)
  new 20 (Conv 128), 23 (Conv 256) -> random (downsample trong head, so kenh khac)
  Detect 26: level1(P3) <- old 0, level2(P4) <- old 1; level0(P2) random
"""
import argparse

import torch


def unwrap(m):
    for _ in range(6):
        if isinstance(m, dict):
            m = m.get("model") if m.get("model") is not None else m.get("ema")
        elif hasattr(m, "model") and not hasattr(m, "yaml"):
            m = m.model
        else:
            break
    return m


LAYER_MAP = {i: i for i in range(17)}
LAYER_MAP.update({22: 16, 25: 19})
DET_NEW, DET_OLD = 26, 23


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nc", type=int, default=7)
    a = ap.parse_args()

    old = unwrap(torch.load(a.src, map_location="cpu", weights_only=False))
    osd = old.state_dict()

    from ultralytics.nn.tasks import DetectionModel
    new = DetectionModel(a.yaml, nc=a.nc, verbose=False)
    nsd = new.state_dict()

    sd, miss = {}, []
    for k, v in nsd.items():
        if not k.startswith("model."):
            continue
        parts = k.split(".")
        li = int(parts[1])
        suf = ".".join(parts[2:])
        src = None
        if li in LAYER_MAP:
            src = f"model.{LAYER_MAP[li]}.{suf}"
        elif li == DET_NEW:
            # sufs dang 'cv2.0.0.weight' / 'cv3.0.0.weight' / 'dfl.conv.weight'
            if suf.startswith(("cv2.", "cv3.")):
                rest = suf.split(".", 1)[1]
                lvl = int(rest.split(".")[0])
                tail = rest.split(".", 1)[1]
                if lvl in (1, 2):
                    src = f"model.{DET_OLD}.{suf.split('.')[0]}.{lvl - 1}.{tail}"
            elif suf.startswith("dfl."):
                src = f"model.{DET_OLD}.{suf}"
        if src and src in osd and osd[src].shape == v.shape:
            sd[k] = osd[src]
        else:
            miss.append(k)

    new.load_state_dict(sd, strict=False)
    torch.save({"model": new}, a.out)
    n = sum(p.numel() for p in new.parameters())
    print(f"copied={len(sd)}/{len([k for k in nsd if k.startswith('model.')])}  not-copied={len(miss)}")
    print(f"params={n:,} -> {a.out}")
    for m in miss:
        print("  random:", m)


if __name__ == "__main__":
    main()
