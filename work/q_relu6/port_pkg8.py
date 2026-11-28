from pathlib import Path
PKG = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
f = PKG / "02_training/intent/train_export_intent.py"
s = f.read_text(encoding="utf-8")
s = s.replace('DATA = ROOT / "data"', 'DATA = ROOT / "01_dataset/intent"')
s = s.replace('FW = ROOT / "firmware/baseline/main"', 'FW = ROOT / "03_firmware/esp32s3_infer/main"')
s = s.replace('OUT = ROOT / "export/intent_final"', 'OUT = ROOT / "02_training/intent"')
f.write_text(s, encoding="utf-8")
print("intent script patched")
# fix typo in repro doc
r = PKG / "00_docs/02_TAI_LAP_END_TO_END.md"
t = r.read_text(encoding="utf-8").replace("# 21399 dòng (170 it unique .jpg/.png)", "# 21.399 dòng (17.399 ảnh unique)")
r.write_text(t, encoding="utf-8")
print("typo fixed")
