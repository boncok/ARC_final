#!/usr/bin/env bash
# Cai model int8 vao firmware: copy det_model.cc/.h + model_config.h va ghi
# nguong per-class (THR) vao logic.c.
#   bash 02_training/quantize/install_to_firmware.sh <tag> [thr_csv]
# Vi du THR mac dinh = nguong da tune cho qat_da4 (320 anh val, 2-fold CV):
#   THR="0.450f, 0.412f, 0.663f, 0.638f, 0.600f, 0.688f, 0.587f"
set -euo pipefail
PKG="$(cd "$(dirname "$0")/../.." && pwd)"
TAG="${1:-da4}"
SRC="$PKG/02_training/_work/exp_$TAG"
DEST="$PKG/03_firmware/esp32s3_infer/main"
THR="${2:-${THR:-0.450f, 0.412f, 0.663f, 0.638f, 0.600f, 0.688f, 0.587f}}"

[ -f "$SRC/det_model.cc" ] || { echo "Thieu $SRC/det_model.cc - chay export_int8.sh truoc"; exit 1; }
cp "$SRC/det_model.cc" "$SRC/det_model.h" "$DEST/models/"
cp "$SRC/model_config.h" "$DEST/"
"${PY:-python}" - "$DEST/logic.c" "$THR" <<'PY'
import re, sys
path, thr = sys.argv[1], sys.argv[2]
s = open(path, encoding="utf-8").read()
line = ("const float ANSWER_THR_CLASS[NUM_CLASSES] = {%s};"
        "  /* tuned on 320 val imgs, per-class thresholds */" % thr)
new, n = re.subn(r"const float ANSWER_THR_CLASS\[NUM_CLASSES\] = \{[^}]*\};[^\n]*",
                 line, s)
assert n == 1, "khong tim thay ANSWER_THR_CLASS trong logic.c"
open(path, "w", encoding="utf-8").write(new)
print("ANSWER_THR_CLASS =", thr)
PY
echo "== DONE: model $TAG da vao $DEST; build lai firmware =="
