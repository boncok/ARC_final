cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION
cat > 02_training/runs_args/README.md <<'EOF'
# runs_args - log siêu tham số của các lần train gốc

Mỗi thư mục con là một lần train do Ultralytics ghi lại:

| Run | Giai đoạn |
|---|---|
| qatsup | 1 - QAT + KD trên tập in-domain (120 ep) |
| qatsup_coco2 | 2 - thêm COCO (40 ep) |
| qatsup_coco3_rec | 3 - re-calibrate in-domain (8 ep) |
| qatsup_coco5 | 4 - thêm tập web (30 ep) |
| qatsup_coco5_rec2 | 5 - re-calibrate in-domain (3 ep) |
| q_da2 / q_da3 | thí nghiệm domain adaptation (không dùng cho bản nộp) |
| q_da4 | **6 - giai đoạn tạo ra model nộp** (8 ep, LR 0.002, B48, seed 779) |

Các tệp `args.yaml` ở đây là **nhật ký của lần chạy gốc**, nên bên trong vẫn còn đường dẫn
tuyệt đối của workspace lúc train (ví dụ `F:/tele/.../work/ds_mixed/data_da2.yaml`).
Chúng **không dùng để chạy lại** - bản tái lập nằm ở:

* `02_training/detect/run_chain.sh` (chuỗi 6 giai đoạn) hoặc `train_detect.sh` (1 giai đoạn)
* `01_dataset/data_da2.yaml` và `01_dataset/data_ds_local.yaml` (đường dẫn tương đối)

`results.csv` trong mỗi thư mục là đường cong loss/mAP của lần train đó.
`data.yaml`, `data_web.yaml`, `train.txt`, `train_web.txt` là bản chụp danh sách dữ liệu
tại thời điểm train (cũng dùng đường dẫn tuyệt đối của workspace gốc).
EOF
python - <<'PY'
from pathlib import Path
Q = chr(96)
p = Path("02_training/README.md")
s = p.read_text(encoding="utf-8")
old = "runs_args/  args.yaml + results.csv của 8 lần train"
new = "runs_args/  args.yaml + results.csv của 8 lần train (nhật ký gốc, xem runs_args/README.md)"
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("ok")
PY
bash ../work/q_relu6/mksums.sh | tail -2
sha256sum -c SHA256SUMS.txt --quiet | head -2; echo FINAL_VERIFY_OK