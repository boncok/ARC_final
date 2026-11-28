# -*- coding: utf-8 -*-
import sys, runpy
W = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work"
P = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/pysandbox"
for p in (P, W):
    if p not in sys.path:
        sys.path.insert(0, p)
import lite_head  # noqa: F401  (needed for unpickling DetectLite)
sys.argv = [r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/scripts/09_build_sub_final.py"] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
