#!/usr/bin/env bash
# ============================================================================
# Pipeline xuat model -> int8 TFLite -> firmware overlay.
#   bash export/run_export.sh [weights] [calib_images]
# Chang A (torch) chay trong venv chinh, chang B (TF) trong venv tfvenv.
# GPU dang ban train -> moi buoc eval/export deu chay CPU.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
W="${1:-work/soups/soup_v18.pt}"
N="${2:-250}"

MAIN_PY=F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe
TF_PY=F:/tele/edge-ai-challenge-2026-lan-2/_env/tfvenv/Scripts/python.exe
QUAL=F:/tele/edge-ai-challenge-2026-lan-2/egde-ai-challenge-2026-lan-2-qualifiers

export PYTHONPATH="$ROOT/work/pysandbox"
export MPLCONFIGDIR="$ROOT/work/mpl"
export YOLO_CONFIG_DIR="$ROOT/work/ultralytics"
export LAN2_DATA="$QUAL"

echo "== [A] torch export head -> onnx ($W) =="
"$MAIN_PY" export/export_onnx.py --weights "$W" --outdir export/out

echo "== [A2] calib $N anh =="
"$MAIN_PY" export/make_calib.py --n "$N" --out "$ROOT/export/out/calib_$N.npy"

echo "== [A3] onnxsim (Pad tinh) =="
"$TF_PY" export/simplify_onnx.py --in export/out/model.onnx --out export/out/model_sim.onnx

echo "== [A4] mAP FP32 torch (120 anh val sach, CPU) =="
"$MAIN_PY" export/eval_fp32.py --weights "$W" --limit 120 --outdir export/out --device cpu

echo "== [B1] onnx -> SavedModel (onnx2tf -tb tf_converter) =="
rm -rf export/_tmp/o2t
"$TF_PY" -m onnx2tf -i "$(cygpath -m "$ROOT/export/out/model_sim.onnx")" \
    -o "$(cygpath -m "$ROOT/export/_tmp/o2t")" -b 1 -ois 1,240,320,3 \
    -tb tf_converter -osd -coion > export/_tmp/onnx2tf.log 2>&1 \
    || { echo "onnx2tf FAILED - xem export/_tmp/onnx2tf.log" ; tail -30 export/_tmp/onnx2tf.log ; exit 1; }

echo "== [B2] int8 quantization =="
"$TF_PY" export/convert_tflite.py \
    --savedmodel "$(cygpath -m "$ROOT/export/_tmp/o2t")" \
    --calib "$(cygpath -m "$ROOT/export/out/calib_$N.npy")" \
    --out "$(cygpath -m "$ROOT/export/out/model_int8.tflite")" \
    --float_out "$(cygpath -m "$ROOT/export/out/model_float32.tflite")"

echo "== [B3] verify int8 vs FP32 =="
"$TF_PY" export/eval_tflite.py \
    --tflite "$(cygpath -m "$ROOT/export/out/model_int8.tflite")" \
    --onnx "$(cygpath -m "$ROOT/export/out/model_sim.onnx")" \
    --limit 120 --outdir "$(cygpath -m "$ROOT/export/out")"

echo "== [B4] C array (ban int8, symbol det_model_int8) =="
"$TF_PY" export/gen_c_array.py --tflite export/out/model_int8.tflite \
    --outdir export/out --also "" --symbol det_model_int8 --hname det_model_int8.h --ccname det_model_int8.cc

echo "== [B5] firmware model_config_int8.h =="
"$TF_PY" export/gen_firmware.py --tflite export/out/model_int8.tflite \
    --outdir export/firmware_overlay --dtype int8 --hname model_config_int8.h \
    --symbol det_model_int8 --hfile det_model_int8.h

# Artifact dang ship la int16 (QAT). Neu da co model_int16.tflite thi day lai overlay chinh
# (det_model.cc + model_config.h) de lan chay PTQ nay khong "ha cap" overlay ve int8.
if [ -f export/out/model_int16.tflite ]; then
    echo "== [B6] giu overlay chinh = int16 (model_int16.tflite) =="
    "$TF_PY" export/gen_c_array.py --tflite export/out/model_int16.tflite \
        --outdir export/out --also export/firmware_overlay/models \
        --symbol det_model --hname det_model.h --ccname det_model.cc
    "$TF_PY" export/gen_firmware.py --tflite export/out/model_int16.tflite \
        --outdir export/firmware_overlay --dtype int16 --hname model_config.h \
        --symbol det_model --hfile det_model.h
    cp -f export/firmware_overlay/firmware_meta.json export/firmware_overlay/firmware_meta_int16.json
else
    echo "!! chua co export/out/model_int16.tflite -> overlay chinh dang la int8 (gen theo model_int8.tflite)"
fi

echo "== [C] kiem chung decode C (gcc host) =="
mkdir -p export/_tmp
gcc -O2 -std=c11 -I export/firmware_overlay -o export/_tmp/test_logic.exe \
    export/host_decode_test/test_logic.c export/firmware_overlay/logic.c -lm
"$TF_PY" export/host_decode_test/verify.py

echo "== [D] syntax check overlay =="
gcc -fsyntax-only -std=c11 -Wall -Wextra -I export/firmware_overlay export/firmware_overlay/logic.c
gcc -fsyntax-only -x c++ -std=c++17 -Wall -Wextra \
    -I export/firmware_overlay/_syntaxcheck -I export/firmware_overlay/_syntaxcheck/models \
    -I export/firmware_overlay export/firmware_overlay/infer.cc
gcc -fsyntax-only -x c++ -std=c++17 -Wall -Wextra export/firmware_overlay/models/det_model.cc

echo "== DONE =="
ls -l export/out/model_int8.tflite export/out/model_int16.tflite export/out/verify_int8.json 2>/dev/null || true
"$TF_PY" -c "import json;d=json.load(open('export/out/verify_int8.json'));print('mAP50',d['map50']);print('delta',d['delta_int8_vs_onnx']);print('size MB',d['tflite']['tflite_mb'])"