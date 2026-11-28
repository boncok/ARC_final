cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
cat > LARGE_FILES_OMITTED.txt <<'EOF'
DANH SACH FILE LON / TRUNG GIAN KHONG DUA LEN GITHUB
=====================================================
Repo nay chua: ma nguon, tai lieu, cau hinh, model nho, model C array (.cc) va firmware.
Cac file duoi day bi loai bo (da co trong .gitignore) - xem quy tac ben duoi de tai lai / sinh lai.

--- QUY TAC LOAI BO ---
/final       : thu muc FINAL_SUBMISSION/01_dataset/**/images/** va **/labels/**  (~766 MB)
               -> dataset goc BTC + COCO + anh tu sinh (synth2/synth3) + anh web
               -> sinh lai: FINAL_SUBMISSION/00_docs/02_TAI_LAP_END_TO_END.md (buoc 1-2)
               -> liet ke day du: FINAL_SUBMISSION/01_dataset/train_da2.txt
/solution/dataset/images/  (~511 MB) ban sao dataset cua vong loai
/work/coco/, /work/ds_local/, /work/ds_all/, /work/ds_mixed/, /work/synth*, /work/webdata/
/work/runs/, /work/soups/, /work/q_relu6/*.pt   checkpoint trong qua trinh train
/export/relu6/_tmp/, /export/relu6/_exp_*/      build trung gian cua export int8
/export/qat/, /export/qat_int8/, /export/_exp/, /export/_tmp/
/weights/clip/                                  ViT-B-32 (chi dung khi lam viec voi YOLO-World)
yolov8s-worldv2.pt                              model YOLO-World (vong loai)
*.pt >30MB: solution/models/teacher_q_m320_best.pt (40,5 MB)
             FINAL_SUBMISSION/02_training/models/teacher_q_m320_best.pt (40,5 MB)
             FINAL_SUBMISSION/02_training/models/chain/*.pt (5 checkpoint trung gian)
**/calib_*.npy                                  du lieu calib luong tu hoa (tai sinh bang make_calib.py)
**/build/, export/**/*.onnx, export/**/*.tflite, **/*.a, **/*.o, **/*.elf
/submission/, *.csv ban nop (13-15 MB), /submission_v22/, /work/verify_*/
--- VAN CON TRONG REPO (can thiet de tai lap) ---
FINAL_SUBMISSION/02_training/models/det_model.cc         (33 MB tong cac .cc - mang INT8 cho TFLite Micro)
FINAL_SUBMISSION/03_firmware/esp32s3_infer/main/models/*.cc
FINAL_SUBMISSION/03_firmware/prebuilt/*.bin              (1,6 MB firmware da build)
FINAL_SUBMISSION/02_training/models/model_FINAL_*.pt tflite (1,19 MB / 388 KB)
log huan luyen (*.log, 87 MB)                            de doi chieu lich su

--- KICH THUOC ---
File trong repo: ~7.200 file / ~240 MB
Thu muc goc day du (truoc khi loai bo): ~36.500 file / ~35 GB
EOF
git add -A 2>&1 | grep -v "could not open directory 'data/'" | tail -2
git -c core.quotepath=false ls-files > /tmp/staged.txt
while IFS= read -r f; do [ -f "$f" ] && stat -c "%s %n" "$f"; done < /tmp/staged.txt > /tmp/staged_sizes.txt
awk '{s+=$1} END {print "staged: "NR" files, "s/1e6" MB"}' /tmp/staged_sizes.txt
git commit -q -m "Edge AI Challenge 2026 - giai phap vong chung ket (detector YOLO11-P2 QAT + TextCNN intent tren ESP32-S3)

- FINAL_SUBMISSION/: 00_docs, 01_dataset (manifest+config), 02_training, 03_firmware
- solution/, export/, firmware/, work/: code va log cua qua trinh lam
- File lon (dataset, checkpoint trung gian) bi loai bo, xem LARGE_FILES_OMITTED.txt" 2>&1 | tail -5
git log --oneline | head -3
echo "=== objects size"; du -sh .git