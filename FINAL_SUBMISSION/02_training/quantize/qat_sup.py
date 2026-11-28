# -*- coding: utf-8 -*-
"""QAT modules for supervised from-scratch training (ultralytics trainer).

Replaces each ultralytics Conv with:
  * QInner: fake-quant on the conv INPUT activation + per-channel WEIGHTS
  * QAct:   fake-quant on the post-BN+activation output (the tensor TFLite stores)
No closures/hooks -> checkpoints stay picklable. Observers calibrate for a few
batches (forward stays exact while calibrating) then freeze.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "export/qat", ROOT / "export"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from qat_distill import MinMaxObserver, fake_quant_act, fake_quant_weight_perchannel  # noqa: E402
from ultralytics.nn.modules.conv import Conv as UConv  # noqa: E402


class QInner(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv
        self.obs = MinMaxObserver(momentum=0.9)

    def forward(self, x):
        if self.obs.enabled:
            x = fake_quant_act(x, self.obs)
        w = fake_quant_weight_perchannel(self.conv.weight) if self.obs.enabled else self.conv.weight
        return F.conv2d(x, w, self.conv.bias, self.conv.stride, self.conv.padding,
                        self.conv.dilation, self.conv.groups)


class QAct(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.act = act
        self.obs = MinMaxObserver(momentum=0.9)

    def forward(self, x):
        return fake_quant_act(self.act(x), self.obs)


def wrap_model(m):
    n = [0]

    def rec(parent):
        for name, child in parent.named_children():
            if isinstance(child, UConv):
                child.conv = QInner(child.conv)
                child.act = QAct(child.act)
                n[0] += 1
            else:
                rec(child)

    rec(m)
    return n[0]


def all_obs(m):
    return [mod for mod in m.modules() if isinstance(mod, MinMaxObserver)]


def freeze(m):
    for o in all_obs(m):
        o.calibrating = False


def sync_obs(src, dst):
    a, b = all_obs(src), all_obs(dst)
    assert len(a) == len(b), (len(a), len(b))
    for x, y in zip(a, b):
        y.lo.copy_(x.lo)
        y.hi.copy_(x.hi)
        y.n_seen.copy_(x.n_seen)
        y.calibrating = False


def unwrap(m):
    for name, child in list(m.named_children()):
        if isinstance(child, QInner):
            setattr(m, name, child.conv)
        elif isinstance(child, QAct):
            setattr(m, name, child.act)
        else:
            unwrap(child)
