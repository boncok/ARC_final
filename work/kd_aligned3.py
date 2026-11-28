# -*- coding: utf-8 -*-
"""Aligned KD (P3/P4 features + class logits) PLUS a P2/4 term distilled from the
teacher backbone at the same stride.

The 20M yolo11m teacher has no P2 detection level, but its backbone does produce a
stride-4 map (layer 2, C3k2, 256 ch at 320 input -> 80x80), exactly the grid the
student's P2 neck level uses. Distilling that map gives the student's finest level
a dense supervision signal instead of only the box/class losses.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from kd_aligned import FeatureHook
from kd_aligned2 import KdModel2


class KdModel3(KdModel2):
    def __init__(self, teacher_model, student_model, offset: int = 1, dis: float | None = None,
                 dis_cls: float = 0.5, dis_p2: float = 1.0, t_p2_idx: int = 2):
        self._p2_s: dict = {}
        self._p2_t: dict = {}
        self._p2_hooks: list = []
        self.p2_layer = None
        self.dis_p2 = float(dis_p2)
        self.t_p2_idx = int(t_p2_idx)
        super().__init__(teacher_model, student_model, offset=offset, dis=dis, dis_cls=dis_cls)

        device = next(self.student_model.parameters()).device
        student_model.eval()
        self.teacher_model.eval()
        with torch.no_grad():
            self.student_model(torch.zeros(2, 3, 320, 320, device=device))
            self.teacher_model(torch.zeros(2, 3, 320, 320, device=device))
        self._student_feats.clear()
        self._teacher_feats.clear()
        s_p2 = self._p2_s[0]
        t_p2 = self._p2_t[0]
        sd, td = s_p2.shape[1], t_p2.shape[1]
        assert s_p2.shape[-2:] == t_p2.shape[-2:], (s_p2.shape, t_p2.shape)
        self.p2_proj = nn.Sequential(
            nn.Conv2d(sd, td, 1, 1, 0),
            nn.ReLU(inplace=True),
            nn.Conv2d(td, td, 1, 1, 0),
        ).to(device)
        student_model.train()
        print(
            f"[kd-aligned3] P2 KD student_l={self.p2_layer} teacher_l={self.t_p2_idx} "
            f"ch {sd}->{td} dis_p2={self.dis_p2} grid={tuple(s_p2.shape[-2:])}",
            flush=True,
        )

    # ---- hook plumbing ----
    def _register_feature_hooks(self) -> None:
        super()._register_feature_hooks()
        for h in self._p2_hooks:
            h.remove()
        self._p2_hooks = []
        if not hasattr(self, "t_p2_idx"):
            return
        sm = self.student_model
        tm = self.teacher_model
        if getattr(self, "p2_layer", None) is None:
            # finest detection level of the student (offset-sliced feats_idx skips it)
            self.p2_layer = int(sm.model[-1].f[0])
        self._p2_hooks.append(sm.model[self.p2_layer].register_forward_hook(FeatureHook(self._p2_s, 0)))
        if tm is not None:
            self._p2_hooks.append(tm.model[self.t_p2_idx].register_forward_hook(FeatureHook(self._p2_t, 0)))

    def _remove_feature_hooks(self) -> None:
        for h in self._p2_hooks:
            h.remove()
        self._p2_hooks = []
        super()._remove_feature_hooks()

    def __getstate__(self):
        self._p2_s.clear()
        self._p2_t.clear()
        state = super().__getstate__()
        state["_p2_hooks"] = []
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._p2_s = {}
        self._p2_t = {}
        self._p2_hooks = []

    def loss(self, batch, preds=None):
        out = super().loss(batch, preds)
        if not self.training or self.dis_p2 <= 0:
            return out
        s = self._p2_s.get(0)
        t = self._p2_t.get(0)
        if s is None or t is None:
            return out
        s = self.p2_proj(s.float())
        t = t.float()
        if s.shape != t.shape:
            return out
        term = F.mse_loss(s, t) * self.dis_p2
        out[0][-1] = out[0][-1] + term * batch["img"].shape[0]
        out[1]["dis_loss"] = out[1]["dis_loss"] + term.detach()
        return out


class _Patched3(KdModel3):
    _offset = 1
    _dis = None
    _dis_cls = 0.5
    _dis_p2 = 1.0
    _t_p2 = 2

    def __init__(self, teacher_model, student_model):
        KdModel3.__init__(self, teacher_model, student_model,
                          offset=type(self)._offset, dis=type(self)._dis,
                          dis_cls=type(self)._dis_cls, dis_p2=type(self)._dis_p2,
                          t_p2_idx=type(self)._t_p2)


def install3(offset: int = 1, dis: float | None = None, dis_cls: float = 0.5,
             dis_p2: float = 1.0, t_p2_idx: int = 2):
    import ultralytics.engine.trainer as tr
    import ultralytics.nn.distill_model as dm

    _Patched3.__name__ = "DistillationModel"
    _Patched3._offset = offset
    _Patched3._dis = dis
    _Patched3._dis_cls = dis_cls
    _Patched3._dis_p2 = dis_p2
    _Patched3._t_p2 = t_p2_idx
    dm.DistillationModel = _Patched3
    tr.DistillationModel = _Patched3
    return _Patched3
