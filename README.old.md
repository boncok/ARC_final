# FINAL_VONG_LOAI — đóng gói toàn bộ lời giải vòng loại (mốc dừng 09/11)

Thư mục này gom **toàn bộ** những gì đã làm cho vòng loại Edge AI Challenge 2026:
code, model đã train, log, bản nộp, tài liệu phân tích và các thí nghiệm thất bại
(giữ lại để đối chiếu). Mọi đường dẫn trong `solution/` đã được chuyển sang dạng
tương đối nên **chạy được từ chính thư mục này**, không phụ thuộc workspace cũ.

---

## 1. Kết quả cuối

**Bản nộp:** `submission/submission_FINAL.csv` — 8.000 dòng (4.000 DETECTION + 4.000 INTENT),
118.001 box, 23.636 box có score ≥ 0,5, 0 box ngoài biên, không ảnh rỗng, tối đa 100 box/ảnh.

| Hạng mục | Giá trị |
|---|---|
| Model detection | soup 2 checkpoint YOLO11t, **199.253 tham số** (trần 200.000) |
| Input khi suy luận | **320×240** (ảnh gốc, hệ số letterbox = 1,0 ⇒ không phóng to) |
| Ensemble / TTA | **Không** (soup là trung bình trọng số → vẫn 1 model, 1 lần suy luận) |
| Hậu xử lý | conf 0,0005 · NMS IoU 0,65 · max_det 100 |
| mAP50 val sạch (320 ảnh) | **0,9325** (mAP50-95 0,7423) |
| mAP50 test ước tính | ≈ 0,925 (offset val→test đo được là −0,0073) |
| Intent | TextCNN 41.429 tham số + luật OOV, val accuracy 1,0000 |
| **Điểm S ước tính** | **≈ 94,8** (công thức S = 70×mAP50 + 30×accuracy) |
| LB thật đã đạt | **92,95** (bản `q_kd1`, trước khi tối ưu tiếp) |

Cách ước tính: bản LB 92,95 có val sạch 0,9066 ⇒ suy ra mAP50 test ≈ 0,8993, tức
**val sạch lạc quan hơn test ~0,0073**. Áp offset đó cho 0,9325 → test ≈ 0,9253 →
S ≈ 94,8. Intent gần như chắc chắn đúng 100% (xem mục 4).

> **Lưu ý quan trọng:** bản 20M tham số (YOLO11m, `models/teacher_q_m320_best.pt`) đạt
> val sạch **0,9990** và nếu nộp sẽ được ≈ 99,8 điểm, **nhưng vượt ràng buộc slide 5**
> (≤200.000 tham số). Bản nộp trong thư mục này tuân thủ ràng buộc. Quyết định nộp bản
> nào là của bạn — BTC vòng loại có kiểm tra ràng buộc hay không thì chưa rõ.

---

## 2. Ràng buộc của đề (slide Training 1) và mức tuân thủ

| Ràng buộc (slide 5) | Bản nộp này | Ghi chú |
|---|---|---|
| Parameters detection ≤ 200.000 | **199.253** ✅ | đo bằng cách đếm `parameters()` sau khi unwrap |
| Quantization INT8 ≤ 1,5 MB | chưa làm ⚠️ | model FP32 hiện 0,90 MB nên INT8 chắc chắn đạt; đây là bước deploy ESP32-S3, không ảnh hưởng điểm vòng loại |
| Input image ≤ 320×240 | **320×240** ✅ | ảnh gốc đúng bằng ngưỡng; letterbox 320×320 chỉ đệm thêm, r = 1,0 |
| Không ensemble/TTA khi suy luận | ✅ | soup = trung bình trọng số 2 checkpoint cùng kiến trúc |
| Latency ≤ 10 s | ✅ | 7,2 ms/ảnh @320 trên Arc B580 (CPU/ESP32 chưa đo) |
| Không dùng dữ liệu test ẩn để train/pseudo-label | ✅ | chỉ train trên 6.000 ảnh train; 320 ảnh val sạch giữ làm hold-out |

---

## 3. Pipeline (đã kiểm chứng tái lập)

```
6.000 ảnh train (320×240) + nhãn YOLO (38.774 box, 7 lớp)
        │
        ├─ (01) kiểm tra 38.774 nhãn — 0 lỗi; chia 5.400 train / 600 val
        ├─ (02) average-hash: 280/600 ảnh val gần-trùng train
        │        ⇒ giữ 320 ảnh "val sạch" làm thước đo trung thực
        │
        ├─ (03) train YOLO11m 20M @320 (giáo viên) → val sạch 0,9990
        │
        ├─ (03) DISTILLATION → YOLO11t 199k (student)
        │        q_kd1  244 ep → 0,9182   (LB thật 92,95)
        │        q_kd2  300 ep → 0,9274
        │        q_kd3  120 ep trên 5.680 ảnh → 0,9286
        │        soup(q_kd2, q_kd3) → 0,9325  ← dùng cho bản nộp
        │
        ├─ (05) sweep hậu xử lý → conf 0,0005 · IoU 0,65 · max_det 100
        │
        ├─ (06,07) intent: TF-IDF+LogReg và TextCNN đều 1,0000
        │           + luật OOV (vật thể ngoài 7 lớp ⇒ OUT_OF_SCOPE)
        │
        └─ (09) dựng submission → submission_FINAL.csv
```

**Tái lập byte-identical:** chạy `09_build_sub_final.py` từ thư mục này cho ra file
**giống hệt từng byte** với `submission/submission_FINAL.csv` (đã kiểm bằng `cmp`).
Đây là bằng chứng toàn bộ pipeline trong package là đúng, không thiếu file.

---

## 4. Vì sao 199k làm được 0,93 (distillation)

Khoảng cách giữa student 199k và giáo viên 20M là **0,07 mAP50**. Train thường
(không distillation) từ đầu chỉ đạt **0,63** ở cùng kiến trúc — distillation đóng
góp **+0,30 mAP50**, tức gần như toàn bộ năng lực của model nhỏ đến từ giáo viên.

Cơ chế (Ultralytics `nn/distill_model.py`): gắn `FeatureHook` vào 3 mức neck + head
của giáo viên, loss = **score-weighted L2** trên feature map (`loss_sl2`, trọng số
theo `sigmoid(score).max`), có `projector` 1×1 Conv khớp số kênh student → teacher.

**Đường cong học** (mAP50 in-train của q_kd1): ep11 0,616 → ep65 0,874 →
ep119 0,908 → ep186 0,916 → ep231 0,918.

**Intent** — hai hướng độc lập đều đạt trần:
- TF-IDF (word 1–2 + char_wb 2–5) + LogisticRegression C=20: CV 5-fold **0,9998**
- TextCNN (embedding 48, Conv1D k=2/3/4 ×64, global max pool, dropout 0,3): val **1,0000**, 41.429 params

Nhưng cả hai đều **sai quy ước OOV**: câu hỏi về vật thể *ngoài 7 lớp* phải là
OUT_OF_SCOPE bất kể mẫu câu ("ở đâu / bao nhiêu / có … không"). Bằng chứng trên
1.014 câu hỏi vị trí trong train: LOCATION 911 (90,1% có tên lớp) vs OUT_OF_SCOPE 103
(**0%** có tên lớp). Luật OOV sửa **148 câu** trên test; trên train rule không
override câu nào (0 false positive). Phân bố cuối: 800/800/800/798/802 — đúng 1/5 mỗi lớp.

---

## 5. Thí nghiệm đã thử và bị loại (giữ lại để khỏi làm lại)

| Thí nghiệm | Kết quả | Kết luận |
|---|---|---|
| TTA (flip) | 0,9268 → 0,9268 | **không thêm điểm**, mà lại vi phạm ràng buộc ⇒ bỏ |
| Suy luận 384 / 448 / 512 | 0,9392 / **0,9486** / 0,9366 | tăng độ phân giải có lợi nhưng **vượt ràng buộc** ⇒ không dùng |
| Tối ưu hậu xử lý theo từng lớp | 0,9301 (fit) → 0,9271 (hold-out) | **Δ = −0,0005** vs global ⇒ overfit 320 ảnh ⇒ bỏ |
| Soft-NMS (gaussian σ 0,3–1,0) | 0,9021–0,9038 | giảm 0,025 ⇒ bỏ |
| Tile / SAHI 2×2 | 0,664 | giảm mạnh ⇒ bỏ |
| Pseudo-label 60 ảnh test (LAN 2) | LB 84,27 → 82,49 | học lại sai số của teacher ⇒ **cấm dùng** |
| Kiến trúc P2–P4 (stride 4) | 192.085 / 193.501 params | forward 240×320 OK **nhưng** không transfer được weight từ q_kd2 (90 tensor random, Detect chỉ 8 kênh) và lưới P3 ở 240×320 (30×40) **không mịn hơn** 320×320 (40×40) ⇒ bỏ |
| q_kd4 multi-scale | ~50 batch / 5 phút | quá chậm ⇒ dừng |
| Model soup best+last (q_kd3) | 0,9288 | kém hơn soup q_kd2+q_kd3 (0,9325) |
| Model soup q_kd2+q_kd3 0,35/0,65 hoặc 0,65/0,35 | 0,9317 / 0,9308 | 50/50 là tốt nhất |
| Nới/thu box (scale biên 0,96–1,04) | 0,9325 → 0,9329 | +0,0003 = nhiễu ⇒ bỏ |

**Kiểm định hold-out của soup** (chia 160/160 ảnh val sạch): soup thắng trên **cả hai nửa**
(A 0,9357 vs 0,9302; B 0,9302 vs 0,9276) ⇒ cải thiện thật, không phải may mắn.

---

## 6. Bảng model

| File | Params | val sạch mAP50 / mAP50-95 | Vai trò |
|---|---|---|---|
| `models/soup_kd3_c_FINAL.pt` | **199.253** | **0,9325** / 0,7423 | **bản nộp cuối** |
| `models/q_kd3_last.pt` | 199.253 | 0,9286 / 0,7764 | soup (50%) |
| `models/q_kd3_best.pt` | 199.253 | 0,9281 / 0,7767 | soup thay thế |
| `models/q_kd2_best.pt` | 199.253 | 0,9274 / 0,7300 | soup (50%) |
| `models/q_kd1_best.pt` | 199.253 | 0,9163 / 0,7055 | bản đã nộp, LB 92,95 |
| `models/q_tiny_best.pt` | 146.001 | 0,6374 / 0,4455 | đối chứng: train thường từ đầu |
| `models/teacher_q_m320_best.pt` | 20.058.405 | 0,9990 / 0,9604 | giáo viên (không nộp) |
| `models/textcnn_intent.pt` | 41.429 | accuracy 1,0000 | phân loại intent |

Số đo trong bảng lấy ở **cùng cấu hình nộp** (320×240, no-TTA, conf 0,0005, IoU 0,65)
bằng `04_eval_q.py --conf 0.0005 --iou 0.65 --clean 1`.

Tất cả checkpoint học sinh đều **199.253 tham số** và nạp được bằng `YOLO(...)`.
`q_kd1_best.pt` trong package đã được **unwrap** khỏi vỏ `DistillationModel`
(bản gốc bọc cả giáo viên nên đếm ra 812.117 tham số — không hợp lệ nếu đem nộp).

---

## 7. Cấu trúc thư mục

```
FINAL_VONG_LOAI/
├─ README.md                     ← bạn đang đọc
├─ MANIFEST.md                   ← SHA-256 các file quan trọng
├─ solution/                     ← LỜI GIẢI CHÍNH (chạy được, đường dẫn tương đối)
│  ├─ README.md / PIPELINE.md / INTENT.md / SETUP.md / SLIDE_COMPARISON.md
│  ├─ scripts/00..09             ← 00 sửa path (khi copy sang máy khác)
│  │                               01 dataset → 02 leak → 03 train → 04 eval
│  │                               05 sweep → 06 intent → 07 OOV → 08 sub (TTA, cũ)
│  │                               09 sub FINAL (đúng bản nộp)
│  ├─ lib/{detlib,xpu_patch}.py  ← NMS/fuse + patch NMS XPU→CPU
│  ├─ dataset/                   ← 5.400 train / 600 val (hardlink, không tốn đĩa)
│  ├─ data/                      ← split, val_clean.txt
│  └─ configs/
├─ analysis/                     ← toàn bộ script phân tích/thí nghiệm (bản gốc)
│                                 ⚠️ các script này còn hard-code F:/tele/... trong
│                                 lúc phân tích; chúng chỉ để tham khảo/đối chiếu
├─ models/                       ← 8 file (.pt)
├─ submission/
│  ├─ submission_FINAL.csv       ← BẢN NỘP (8.000 dòng)
│  ├─ submission_kd_v5.csv       ← bản trước (q_kd3 đơn, 0,9285)
│  ├─ submission_kd_v3.csv       ← bản trước nữa (không hậu xử lý thêm)
│  ├─ submission_rebuild.csv     ← kết quả tái lập (byte-identical với FINAL)
│  └─ sample_submission.csv
├─ results/                      ← eval.md, REPORT_QUALIFIER.md, intent test,
│                                 textcnn_metrics.json, figures/qual_preds.png
├─ configs/                      ← classes.txt + 3 yaml kiến trúc (199k, P2 192k/193k)
├─ logs/                         ← q_kd1..q_kd5 (log + results.csv)
├─ work/                         ← cache dự đoán test (predcache_test_final.npz, 7 MB)
└─ data -> <dữ liệu gốc>         ← junction: train/, test/, intent_*.csv, classes.txt
```

Dữ liệu gốc 1,2 GB **không copy** vào package (dùng junction + hardlink) nên tổng
dung lượng thực chỉ **~600 MB** (trong đó 506 MB là dataset hardlink).

**Đã kiểm chứng lần cuối**: xoá cache, chạy `09_build_sub_final.py` từ ảnh gốc
mất **48 giây** (199.719 det thô → 118.001 det sau hậu xử lý) và cho ra file
**giống hệt từng byte** với `submission_FINAL.csv`.

---

## 8. Cách chạy lại

```bash
# (a) môi trường: Python 3.12 + torch 2.9.1+xpu + ultralytics
#     xem solution/SETUP.md. Trên máy này: ../_env/venv/Scripts/python.exe

export YOLO_CONFIG_DIR=<thư mục ghi được>
export MPLCONFIGDIR=<thư mục ghi được>
export PYTHONIOENCODING=utf-8

# (b) nếu đã copy package sang vị trí khác: sửa path trong dataset/data.yaml
python solution/scripts/00_fix_dataset_path.py

# 1) đánh giá model nộp trên val sạch
python solution/scripts/04_eval_q.py \
    --models models/soup_kd3_c_FINAL.pt --imgsz 320 --tta 0 --clean 1 \
    --conf 0.0005 --iou 0.65
#  → mAP50 0,9325 / mAP50-95 0,7423   ← đúng cấu hình nộp
#  (bỏ --conf/--iou thì dùng mặc định 0,001 · 0,7 → 0,9312 / 0,7420)

# 2) dựng lại submission (byte-identical với submission_FINAL.csv)
python solution/scripts/09_build_sub_final.py \
    --weights models/soup_kd3_c_FINAL.pt \
    --out submission/submission_rebuild.csv

# 3) train lại từ đầu (nếu cần)
python solution/scripts/03_train_det.py ...   # giáo viên YOLO11m @320
#    rồi distillation: thêm --distill <teacher.pt> --dis 6.0
#    (xem logs/q_kd*.log để biết đúng tham số từng run)
```

---

## 9. Những phát hiện kỹ thuật đáng nhớ

1. **NMS trên Intel Arc XPU không có kernel** → Ultralytics rơi về `TorchNMS` chậm
   ~1,3 s/ảnh. Patch `xpu_patch.py` chuyển NMS sang CPU: **45 → 18 s/epoch**.
2. **VRAM 12,5 GB là nút cổ chai**. Batch 8 @1280 tràn 11,9 GB → 5 s/**iteration**
   (chậm 15×); batch 4 mới đúng. Hai job train song song phản tác dụng.
3. **Rò rỉ train/val**: average-hash 8×8 phát hiện 280/600 ảnh val trùng gần train
   ⇒ phải đo trên 320 ảnh val sạch, nếu không mAP bị ảo.
4. **Letterbox 320×320 ≠ 320×240**: Ultralytics luôn đệm về hình vuông. Với ảnh
   320×240, r = 1,0 nên **không phóng to** nội dung — vẫn hợp lệ, nhưng nếu dùng
   `imgsz=448` thì nội dung bị phóng 1,4× ⇒ vi phạm ràng buộc.
5. **`check_imgsz` ép chiều cao 240 → 256** (bội số của stride 32). Muốn đúng 240
   phải vá `Concat`; vá xong mAP sụp 0,38 do lệch căn chỉnh đặc trưng ⇒ **không dùng**.
6. **Distillation là yếu tố quyết định**: +0,30 mAP50 so với train thường cùng kiến trúc.
7. **Pseudo-label và tile inference đều phản tác dụng** — đừng làm lại.
