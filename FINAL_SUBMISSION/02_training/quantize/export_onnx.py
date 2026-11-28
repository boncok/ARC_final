# -*- coding: utf-8 -*-
"""STAGE A - export the DetectLite detector to ONNX with the full decode baked in.

The exported graph takes a 1x3x240x320 float32 RGB image in [0,1] (NO padding),
pads it to 256x320 with 114/255 (exactly like ultralytics letterbox at imgsz 240x320),
runs backbone+neck+head and returns three NHWC tensors (one per detection level):

    ch0      = p_obj  = max_c sigmoid(cls_c)          (probability, ultralytics score)
    ch1..ch4 = cx, cy, w, h  normalised to the ORIGINAL 240x320 image (0..1, cy unpadded)
    ch5..ch11= sigmoid(cls_c) for the 7 classes       (independent probabilities)

Run inside the main venv (needs torch + ultralytics + work/lite_head.py).
"""
import os
ROOT = Path(__file__).resolve().parents[2]
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def add_repo_paths(root: Path):
    for p in (root / "solution" / "lib", root / "work"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


class ClampSiLU(nn.Module):
    """SiLU with the input clamped to [lo, hi].

    The input clamp is what makes int8 PTQ feasible here: SiLU saturates for very
    negative inputs (silu(-40) ~ 1e-16) so a low clip is numerically lossless, while
    a high clip at the 99.99th percentile of the calibration data removes the rare
    +100 outliers that would otherwise blow up the per-tensor activation scale.
    """

    def __init__(self, lo, hi):
        super().__init__()
        self.lo, self.hi = float(lo), float(hi)

    def forward(self, x):
        return F.silu(x.clamp(self.lo, self.hi))

    def extra_repr(self):
        return f"lo={self.lo}, hi={self.hi}"


def swap_silu(module, lo, hi, n=[0]):
    """Replace every nn.SiLU by a ClampSiLU(lo, hi) in place."""
    for name, child in module.named_children():
        if isinstance(child, nn.SiLU):
            setattr(module, name, ClampSiLU(lo, hi))
            n[0] += 1
        else:
            swap_silu(child, lo, hi, n)


class ExportHead(nn.Module):
    """Wrap a trained DetectionModel and bake letterbox-pad + DFL decode into the graph."""

    def __init__(self, det_model, img_h=240, img_w=320, pad_h=8, img_mean_pad=114.0 / 255.0,
                 clamp_box=None, clamp_cls=None, dfl2d=False, raw_dfl=False):
        super().__init__()
        # optional symmetric/asymmetric clamps on the raw head logits. They bound the
        # int8 activation ranges (softmax/sigmoid are shift- and clip-tolerant there),
        # which is what makes PTQ int8 usable for this DFL head.
        self.clamp_box = clamp_box
        self.clamp_cls = clamp_cls
        self.dfl2d = bool(dfl2d)
        self.raw_dfl = bool(raw_dfl)
        self.model = det_model
        self.net = det_model.model  # nn.Sequential of all layers, last = Detect head
        self.save = det_model.save   # indices whose activations must be kept for concat skips
        self.head = self.net[-1]
        self.img_h, self.img_w, self.pad_h = int(img_h), int(img_w), int(pad_h)
        self.pad_value = float(img_mean_pad)
        self.reg_max = int(self.head.reg_max)
        self.nc = int(self.head.nc)
        self.strides = [int(s) for s in self.head.stride.tolist()]
        padded_h, padded_w = self.img_h + 2 * self.pad_h, self.img_w
        # letterbox pad as a CONCAT with a constant block: PADV2 with 4-D paddings is a
        # known trouble spot for the TFLite int8/int16 kernels, CONCATENATION is not.
        self.register_buffer("pad_block",
                             torch.full((1, 3, self.pad_h, self.img_w), self.pad_value),
                             persistent=False)
        proj = torch.arange(self.reg_max, dtype=torch.float32)
        self.register_buffer("dfl_proj", proj, persistent=False)
        for i, st in enumerate(self.strides):
            h, w = padded_h // st, padded_w // st
            gx, gy = torch.meshgrid(
                torch.arange(w, dtype=torch.float32), torch.arange(h, dtype=torch.float32), indexing="xy")
            self.register_buffer(f"gx{i}", gx.reshape(1, 1, h, w), persistent=False)
            self.register_buffer(f"gy{i}", gy.reshape(1, 1, h, w), persistent=False)

    def forward(self, x):
        # x: 1x3x240x320 RGB in [0,1] -> pad 8 rows top/bottom to 256x320 (gray 114)
        if self.pad_h:
            pb = self.pad_block.to(x.dtype).expand(x.shape[0], -1, -1, -1)
            x = torch.cat([pb, x, pb], dim=2)
        y = []
        for m in self.net:
            if m is self.head:
                break
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        feats = [y[j] for j in self.head.f] if isinstance(self.head.f, (list, tuple)) else [y[self.head.f]]
        outs = []
        for i, f in enumerate(feats):
            st = self.strides[i]
            bs, _, h, w = f.shape
            box = self.head.cv2[i](f)
            if self.clamp_box is not None:
                box = box.clamp(self.clamp_box[0], self.clamp_box[1])
            logits = self.head.cv3[i](f)  # 1xncxhxw
            if self.clamp_cls is not None:
                logits = logits.clamp(self.clamp_cls[0], self.clamp_cls[1])
            cls = torch.sigmoid(logits)
            if self.raw_dfl:
                # raw form for MCU-side decode: class probs + 4x16 DFL logits per anchor
                outs.append(cls.permute(0, 2, 3, 1).contiguous())            # 1,h,w,nc
                outs.append(box.view(bs, 4 * self.reg_max, h, w).permute(0, 2, 3, 1).contiguous())  # 1,h,w,64
                continue
            box = box.view(bs, 4, self.reg_max, h, w)
            if self.dfl2d:
                # softmax over the 16 bins as a plain 2-D tensor: avoids the 5-D
                # SOFTMAX kernel (which also blocks int16 in TFLite).
                b = box.permute(0, 1, 3, 4, 2).contiguous()          # bs,4,h,w,16
                b = F.softmax(b.reshape(-1, self.reg_max), dim=1)    # 2-D softmax kernel
                prob = b.view(bs, 4, h, w, self.reg_max).permute(0, 1, 4, 2, 3)
            else:
                prob = F.softmax(box, dim=2)
            dist = (prob * self.dfl_proj.view(1, 1, -1, 1, 1)).sum(2)  # 1x4xhxw (l,t,r,b) in cell units
            gx = getattr(self, f"gx{i}")
            gy = getattr(self, f"gy{i}")
            if gx.shape[2:] != (h, w):
                raise RuntimeError(f"level {i}: feature {tuple(f.shape[2:])} != buffer {tuple(gx.shape[2:])}")
            left, top, right, bottom = dist[:, 0:1], dist[:, 1:2], dist[:, 2:3], dist[:, 3:4]
            cx_px = (gx + 0.5 + (right - left) * 0.5) * st
            cy_px = (gy + 0.5 + (bottom - top) * 0.5) * st
            w_px = (left + right) * st
            h_px = (top + bottom) * st
            cx = cx_px / float(self.img_w)
            cy = (cy_px - float(self.pad_h)) / float(self.img_h)
            ww = w_px / float(self.img_w)
            hh = h_px / float(self.img_h)
            pobj = cls.max(dim=1, keepdim=True).values
            o = torch.cat([pobj, cx, cy, ww, hh, cls], dim=1)  # 1x12xhxw
            outs.append(o.permute(0, 2, 3, 1).contiguous())  # NHWC
        return tuple(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--outdir", default="export/out")
    ap.add_argument("--img", default="240x320", help="HxW fed to firmware (original frame)")
    ap.add_argument("--pad", type=int, default=8, help="rows padded top/bottom (letterbox to stride 32)")
    ap.add_argument("--opset", type=int, default=13)
    ap.add_argument("--dfl2d", type=int, default=0, help="1 = DFL softmax as 2-D [-1,16] (int16-friendly)")
    ap.add_argument("--raw-dfl", type=int, default=0,
                    help="1 = output class probs + 4x16 raw DFL logits per level for MCU-side decode")
    ap.add_argument("--clamp-box", default="none", help="min,max on raw DFL logits ('none' to disable)")
    ap.add_argument("--silu-lo", default="none", help="low clamp on SiLU inputs ('none' to disable)")
    ap.add_argument("--silu-hi", default="none", help="high clamp on SiLU inputs ('none' to disable)")
    ap.add_argument("--clamp-cls", default="none", help="min,max on raw class logits ('none' to disable)")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    a = ap.parse_args()

    root = Path(a.root)
    outdir = Path(a.outdir)
    if not outdir.is_absolute():
        outdir = root / outdir
    outdir.mkdir(parents=True, exist_ok=True)

    add_repo_paths(root)
    import lite_head  # noqa: E402
    lite_head.register()
    from ultralytics import YOLO

    H, W = [int(v) for v in a.img.lower().split("x")]
    model = YOLO(a.weights)
    det = model.model.eval()
    det.fuse()  # fold BN into conv (numerically equivalent, no weight-file change)
    det = det.float()

    head = det.model[-1]
    print(f"[A] weights={a.weights}")
    print(f"[A] class={type(head).__name__} nc={head.nc} reg_max={head.reg_max} "
          f"stride={head.stride.tolist()} params={sum(p.numel() for p in det.parameters())}")

    def _pair(s):
        if s is None or str(s).lower() in ("none", "off", ""):
            return None
        lo, hi = [float(v) for v in str(s).split(",")]
        return (lo, hi)

    if str(a.silu_lo).lower() not in ("none", "off") and str(a.silu_hi).lower() not in ("none", "off"):
        nrep = [0]
        swap_silu(det, float(a.silu_lo), float(a.silu_hi), nrep)
        print(f"[A] ClampSiLU(lo={a.silu_lo}, hi={a.silu_hi}) x{nrep[0]}")

    clamp_box, clamp_cls = _pair(a.clamp_box), _pair(a.clamp_cls)
    print(f"[A] clamp box={clamp_box} cls={clamp_cls}")
    wrapper = ExportHead(det, img_h=H, img_w=W, pad_h=a.pad,
                         clamp_box=clamp_box, clamp_cls=clamp_cls, dfl2d=bool(a.dfl2d),
                         raw_dfl=bool(a.raw_dfl)).eval()
    x = torch.zeros(1, 3, H, W)
    with torch.no_grad():
        outs = wrapper(x)
    for i, o in enumerate(outs):
        print(f"[A] out{i}: {tuple(o.shape)}")
    if a.raw_dfl:
        assert all(o.shape[-1] in (head.nc, 4 * head.reg_max) for o in outs)
    else:
        assert all(o.shape[-1] == 5 + head.nc for o in outs)

    onnx_path = outdir / "model.onnx"
    torch.onnx.export(
        wrapper, (x,), str(onnx_path),
        input_names=["images"], output_names=[f"p{i}" for i in range(len(outs))],
        opset_version=a.opset, do_constant_folding=True, dynamo=False,
    )
    print(f"[A] wrote {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB)")

    # reference outputs on a handful of real images (torch side) for later numerical checks
    ref = {}
    try:
        import numpy as np
        from PIL import Image
        clean = Path(__file__).resolve().parents[2] / "01_dataset/val_vc/val_clean.txt"
        img_dir = ROOT / "01_dataset/val_vc/images"
        names = [l.strip() for l in clean.read_text().splitlines() if l.strip()][:2] if clean.exists() else []
        for n in names:
            arr = np.asarray(Image.open(img_dir / n).convert("RGB"), dtype=np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1)[None]
            with torch.no_grad():
                o = wrapper(t)
            for i, z in enumerate(o):
                ref[f"{n}_p{i}"] = z[0].numpy()  # (h,w,12)
        if ref:
            np.savez(outdir / "ref_torch.npz", **ref)
            print(f"[A] torch reference for {len(ref)} images -> ref_torch.npz")
    except Exception as e:  # pragma: no cover
        print("[A] WARN reference dump failed:", e)

    meta = {
        "weights": str(Path(a.weights).resolve()),
        "input": {"shape": [1, H, W, 3], "layout": "NHWC", "pad_rows": a.pad, "pad_value": 114},
        "outputs": [{"name": f"p{i}", "shape": list(o.shape), "layout": "NHWC"} for i, o in enumerate(outs)],
        "channels": ["p_obj", "cx", "cy", "w", "h"] + [f"cls{k}" for k in range(head.nc)],
        "classes": [model.names[k] for k in range(head.nc)],
        "strides": head.stride.tolist(),
        "params": int(sum(p.numel() for p in det.parameters())),
        "opset": a.opset,
        "silu_clip": (None if str(a.silu_lo).lower() in ("none", "off")
                      else [float(a.silu_lo), float(a.silu_hi)]),
        "clamp_box": list(clamp_box) if clamp_box else None,
        "clamp_cls": list(clamp_cls) if clamp_cls else None,
        "raw_dfl": bool(a.raw_dfl),
    }
    (outdir / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[A] wrote export_meta.json")


if __name__ == "__main__":
    main()
