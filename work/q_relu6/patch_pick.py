from pathlib import Path
p = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6/train_qat_sup.py")
s = p.read_text(encoding="utf-8")
old = 'best = Path(r.save_dir) / "weights" / "best.pt"'
new = 'best = Path(str(os.environ.get("PICK", "best")) and (Path(r.save_dir) / "weights" / (os.environ.get("PICK", "best") + ".pt")))'
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("patched", new)
