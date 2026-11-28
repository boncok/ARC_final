# -*- coding: utf-8 -*-
"""QAT fine-tune for the ReLU6 detector, matching where TFLite quantises.

Differences vs export/qat/qat_v2.py:
  * each ultralytics Conv gets its inner nn.Conv2d wrapped so the INPUT and the
    per-channel WEIGHTS are fake-quantised, and a forward hook fake-quantises the
    module OUTPUT (post-BN + post-ReLU6) — exactly the tensor TFLite stores;
  * bare nn.Conv2d (head logits) keep the normal QConv2d (input/weight/output);
  * cat/interpolate outputs are observed too (TFLite stores them as int8).
The FP32 twin of the same ReLU6 model is the KD teacher on the export-head
outputs (p_obj, cx, cy, w, h, cls probs).

Usage:
  python export/relu6/qat_relu6.py --weights work/runs/q_relu6/relu6base/weights/best.pt \
      --out export/relu6/qat_relu6.pt --epochs 30
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "export", ROOT / "export/qat", ROOT / "solution/lib", ROOT / "work"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import qat_distill as Q  # observers / fake quant / TrainSet
from ultralytics.nn.modules.conv import Conv as UConv


class QInner(nn.Module):
    """Inner conv: fake-quant input + per-channel weights (output handled by hook)."""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv
        self.act = Q.MinMaxObserver()

    def forward(self, x):
        if self.act.enabled:
            x = Q.fake_quant_act(x, self.act)
        w = Q.fake_quant_weight_perchannel(self.conv.weight) if self.act.enabled else self.conv.weight
        return F.conv2d(x, w, self.conv.bias, self.conv.stride, self.conv.padding,
                        self.conv.dilation, self.conv.groups)


HOOK_OBS = []


def wrap_ultralytics_convs(model):
    """Replace inner Conv2d of every ultralytics Conv; hook its post-activation output."""
    n = [0]

    def rec(parent):
        for name, child in list(parent.named_children()):
            if isinstance(child, UConv):
                inner = QInner(child.conv)
                child.conv = inner
                out_obs = Q.MinMaxObserver()
                HOOK_OBS.append(out_obs)
                child.register_forward_hook(
                    lambda mod, inp, out, obs=out_obs: Q.fake_quant_act(out, obs))
                n[0] += 1
            else:
                if isinstance(child, nn.Conv2d):
                    setattr(parent, name, Q.QConv2d(child))
                    n[0] += 1
                else:
                    rec(child)

    rec(model)
    return n[0]


class FQ:
    def __init__(self):
        self.obs = {}
        self.counters = {}
        self.enabled = False
        self.calibrating = True

    def reset(self):
        self.counters = {}

    def apply(self, x, op):
        if not self.enabled:
            return x
        i = self.counters.get(op, 0)
        self.counters[op] = i + 1
        key = (op, i)
        if key not in self.obs:
            self.obs[key] = Q.MinMaxObserver(momentum=0.99)
        return Q.fake_quant_act(x, self.obs[key])


CTX = FQ()
_orig_cat, _orig_interp = torch.cat, F.interpolate


def cat_q(tensors, dim=0, **kw):
    return CTX.apply(_orig_cat(tensors, dim=dim, **kw), "cat")


def interp_q(x, *a, **kw):
    return CTX.apply(_orig_interp(x, *a, **kw), "interp")


def install_patches():
    torch.cat = cat_q
    F.interpolate = interp_q


def uninstall_patches():
    torch.cat = _orig_cat
    F.interpolate = _orig_interp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--teacher", default="",
                    help="FP32 teacher checkpoint (default: same as --weights)")
    ap.add_argument("--out", default="export/relu6/qat_relu6.pt")
    ap.add_argument("--n-train", type=int, default=5520)
    ap.add_argument("--n-val", type=int, default=160)
    ap.add_argument("--n-calib", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu:0")
    ap.add_argument("--img-dir", default=str(ROOT / "work/ds_local/images/train"))
    ap.add_argument("--log", default="export/relu6/qat_relu6_log.json")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)

    import lite_head
    lite_head.register()
    from ultralytics import YOLO
    from export_onnx import ExportHead

    dev = torch.device(a.device)
    print(f"[QATR] loading {a.weights}", flush=True)
    det = YOLO(a.weights).model.float().to(dev)
    det.requires_grad_(True)

    teacher = YOLO(a.teacher or a.weights).model.float().eval().to(dev)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teach_head = ExportHead(teacher, img_h=240, img_w=320, pad_h=8).eval().to(dev)

    nrep = wrap_ultralytics_convs(det)
    student_head = ExportHead(det, img_h=240, img_w=320, pad_h=8).eval().to(dev)
    print(f"[QATR] wrapped {nrep} conv sites", flush=True)

    ds = Q.TrainSet(a.n_train + a.n_val, a.img_dir, seed=a.seed)
    tr = torch.utils.data.Subset(ds, list(range(a.n_train)))
    va = torch.utils.data.Subset(ds, list(range(a.n_train, a.n_train + a.n_val)))
    dl_tr = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=0, drop_last=True)
    dl_va = torch.utils.data.DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=0)

    install_patches()
    CTX.enabled = True
    CTX.calibrating = True
    print(f"[QATR] observer warmup on {a.n_calib} images", flush=True)
    with torch.no_grad():
        for i, xb in enumerate(dl_tr):
            CTX.reset()
            student_head(xb.to(dev))
            if (i + 1) * a.batch >= a.n_calib:
                break
    CTX.calibrating = False
    for m in student_head.modules():
        if isinstance(m, Q.MinMaxObserver):
            m.calibrating = False
    for o in HOOK_OBS:
        o.calibrating = False

    n_mod = sum(1 for m in student_head.modules() if isinstance(m, Q.MinMaxObserver))
    print(f"[QATR] froze {n_mod} module + {len(HOOK_OBS)} hook observers", flush=True)

    opts = [p for p in det.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(opts, lr=a.lr, weight_decay=0.0)
    steps = max(1, len(dl_tr)) * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)

    def losses(out_s, out_t):
        l_obj = l_cls = l_crd = 0.0
        for s, t in zip(out_s, out_t):
            l_obj = l_obj + F.binary_cross_entropy(s[..., 0].clamp(1e-6, 1 - 1e-6), t[..., 0].clamp(0, 1))
            l_cls = l_cls + F.binary_cross_entropy(s[..., 5:].clamp(1e-6, 1 - 1e-6), t[..., 5:].clamp(0, 1))
            l_crd = l_crd + (s[..., 1:5] - t[..., 1:5]).abs().mean()
        n = len(out_s)
        return (l_obj + l_cls) / n + 10.0 * l_crd / n

    hist, best, best_state = [], 1e9, None
    t0 = time.time()
    for ep in range(a.epochs):
        run = nb = 0
        for xb in dl_tr:
            xb = xb.to(dev)
            with torch.no_grad():
                CTX.enabled = False
                ot = teach_head(xb)
            CTX.enabled = True
            CTX.reset()
            os_ = student_head(xb)
            loss = losses(os_, ot)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opts, 5.0)
            opt.step()
            sched.step()
            run += float(loss)
            nb += 1
        vrun = vnb = 0
        with torch.no_grad():
            for xb in dl_va:
                xb = xb.to(dev)
                CTX.enabled = False
                ot = teach_head(xb)
                CTX.enabled = True
                CTX.reset()
                os_ = student_head(xb)
                vrun += float(losses(os_, ot))
                vnb += 1
        rec = {"epoch": ep + 1, "train": run / max(nb, 1), "val": vrun / max(vnb, 1),
               "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 1)}
        hist.append(rec)
        print(f"[QATR] ep{ep+1}/{a.epochs} train={rec['train']:.5f} val={rec['val']:.5f} ({rec['sec']}s)",
              flush=True)
        if rec["val"] < best:
            best = rec["val"]
            best_state = {k: v.detach().clone() for k, v in det.state_dict().items()}

    if best_state is not None:
        det.load_state_dict(best_state)
    uninstall_patches()

    def unwrap(model):
        for name, child in list(model.named_children()):
            if isinstance(child, QInner):
                setattr(model, name, child.conv)
            elif isinstance(child, Q.QConv2d):
                setattr(model, name, child.conv)
            else:
                unwrap(child)
        for m in model.modules():
            m._forward_hooks.clear()

    unwrap(det)
    det = det.cpu()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": det, "qat_relu6": {"hist": hist, "best_val": best, "weights": a.weights,
                                           "teacher": a.teacher or a.weights}}
    torch.save(payload, str(out))
    Path(a.log).write_text(json.dumps({"hist": hist, "best_val": best}, indent=2))
    print(f"[QATR] best val {best:.5f} -> {a.out}; done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
