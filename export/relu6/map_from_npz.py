# -*- coding: utf-8 -*-
"""mAP (and agreement vs champion) for saved torch-checkpoint predictions.

Usage (tf venv):
  python export/relu6/map_from_npz.py work/q_relu6/cmp_champ_val.npz \
      work/q_relu6/cmp_e40_val.npz ...
Pairs each *_val.npz with the matching *_test.npz for 400-image agreement.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
sys.path.insert(0, str(ROOT / "export/relu6"))
sys.path.insert(0, str(ROOT / "solution/lib"))

import tflite_common as C
from cmp_qualifier import compare, load_res


def main():
    C.load_eval_module()
    champ_test = load_res(ROOT / "work/q_relu6/cmp_champ_test.npz")
    for f in sys.argv[1:]:
        p = Path(f)
        if not p.is_absolute():
            p = ROOT / p
        tag = p.stem.replace("cmp_", "").replace("_val", "")
        rv = load_res(p)
        vnames = sorted(rv)
        gt, M = C.load_gt([n + ".png" for n in vnames])
        pred = {n + ".png": {"boxes": rv[n][0] * np.array([320, 240, 320, 240]),
                             "scores": rv[n][1], "cls": rv[n][2]} for n in vnames}
        m50, m95, _ = M.evaluate(pred, gt, f"[{tag}]")
        print(f"{tag}: mAP50={m50:.4f} mAP50-95={m95:.4f}")
        tp = p.with_name(p.name.replace("_val", "_test"))
        if tp.exists() and tag != "champ":
            rt = load_res(tp)
            print(f"--- 400-image agreement vs champ ({tag}) ---")
            compare(rt, champ_test, sorted(rt))


if __name__ == "__main__":
    main()
