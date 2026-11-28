# -*- coding: utf-8 -*-
"""Transfer q_kd2 (P3-P5) -> yolo11 P2-P4 bang cach khop shape tung layer (cho phep dung lai 1 layer nguon).

Ly do: kien truc P2 chen them nhanh P2 lam lech chi so layer, nen REMAP co dinh khong du.
"""
import argparse, sys
from pathlib import Path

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


def layer_sig(sd, li, prefix="model."):
    """Tra ve dict {suffix: shape} cho layer li."""
    out = {}
    p = f"{prefix}{li}."
    for k, v in sd.items():
        if k.startswith(p):
            out[k[len(p):]] = tuple(v.shape)
    return out


def dist(a, b):
    """0 neu giong het; inf neu tap suffix khac; else so tensor lech."""
    if set(a) != set(b):
        return float("inf")
    bad = sum(1 for k in a if a[k] != b[k])
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nc", type=int, default=7)
    a = ap.parse_args()

    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    old = unwrap(ck)
    osd = old.state_dict()

    from ultralytics.nn.tasks import DetectionModel
    new = DetectionModel(a.yaml, nc=a.nc, verbose=False)
    nsd = new.state_dict()

    old_idx = sorted({int(k.split(".")[1]) for k in osd if k.startswith("model.")})
    new_idx = sorted({int(k.split(".")[1]) for k in nsd if k.startswith("model.")})
    old_sig = {i: layer_sig(osd, i) for i in old_idx}
    new_sig = {i: layer_sig(nsd, i) for i in new_idx}

    # layer cuoi la Detect: xu ly rieng
    det_new = new_idx[-1]
    det_old = old_idx[-1]

    mapping, report = {}, []
    for i in new_idx:
        if i == det_new:
            continue
        best, bd = None, float("inf")
        for j in old_idx:
            if j == det_old:
                continue
            d = dist(new_sig[i], old_sig[j])
            if d < bd:
                bd, best = d, j
        if best is not None and bd != float("inf"):
            mapping[i] = best
    sd = {}
    copied = missed = 0
    for i, j in mapping.items():
        for suf, shp in new_sig[i].items():
            ok = f"model.{j}.{suf}"
            if ok in osd and tuple(osd[ok].shape) == shp:
                sd[f"model.{i}.{suf}"] = osd[ok]
                copied += 1
            else:
                missed += 1
    # Detect head: new levels P2(0), P3(1), P4(2) <- old P3(0), P4(1), P5(2)
    # giu nguyen ca 3 muc (khac do phan giai nhung dung kien truc) de khoi tao tot hon random
    for suf, shp in new_sig[det_new].items():
        ok = f"model.{det_old}.{suf}"
        if ok in osd and tuple(osd[ok].shape) == shp:
            sd[f"model.{det_new}.{suf}"] = osd[ok]
            copied += 1
        else:
            missed += 1

    net = new
    net.load_state_dict(sd, strict=False)
    torch.save({"model": net}, a.out)
    n = sum(p.numel() for p in net.parameters())
    print(f"mapping={mapping}")
    print(f"copied={copied} missed={missed} params={n:,} -> {a.out}")


if __name__ == "__main__":
    main()
