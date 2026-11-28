from pathlib import Path
p = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6/build_da2_list.py")
s = p.read_text(encoding="utf-8")
s = s.replace('syn = sorted((ROOT / "work/synth2/320x240/images/train").glob("*.jpg"))',
              'syn = sorted((ROOT / "work/synth2/320x240/images/train").glob("*.jpg"))[:3000]\nsyn3 = sorted((ROOT / "work/synth3/320x240/images/train").glob("*.jpg"))')
s = s.replace('allp = dl + extra + syn + web + web_neg + coco',
              'allp = dl + extra + syn + syn3 * 2 + web + web_neg + coco')
s = s.replace('"synth2", len(syn),', '"synth2", len(syn), "synth3", len(syn3) * 2,')
p.write_text(s, encoding="utf-8")
print("ok")
