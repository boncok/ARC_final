cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
cat > work/q_relu6/fix_compliance.py <<'PYEOF'
from pathlib import Path
P = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
Q = chr(96)
p = P / "00_docs/03_TUAN_THU_KY_THUAT.md"
s = p.read_text(encoding="utf-8")
s = s.replace(Q + "02_training/_work/exp_da4/model.onnx" + Q + " input shape, gen_firmware config",
              Q + "03_firmware/esp32s3_infer/main/model_config.h" + Q + ": "
              + Q + "#define DET_INPUT_H 240" + Q + " / " + Q + "#define DET_INPUT_W 320" + Q)
s = s.replace("serial log khi boot: " + Q + "SELFTEST det 2165 ms" + Q + ", " + Q + "SELFTEST intent 67 ms" + Q,
              "serial log khi boot (xem " + Q + "03_firmware/README.md" + Q + "): "
              + Q + "SELFTEST det 2165 ms" + Q + ", " + Q + "SELFTEST intent 67 ms" + Q)
s = s.replace(Q + "02_training/_work/exp_da4/" + Q, Q + "03_firmware/esp32s3_infer/main/" + Q)
p.write_text(s, encoding="utf-8")
print("compliance doc fixed")
PYEOF
F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe work/q_relu6/fix_compliance.py
cd FINAL_SUBMISSION && bash ../work/q_relu6/mksums.sh | tail -1