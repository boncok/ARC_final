# 07 — Khuyến nghị xếp theo ROI

Tất cả khuyến nghị dưới đây là **đề xuất, chưa được thực hiện**. Báo cáo này chỉ đọc;
không file mã hay dữ liệu nào bị sửa. Mỗi mục ghi rõ **chi phí**, **kỳ vọng**,
**tiêu chí chấp nhận**, và **cách làm cụ thể**.

Bối cảnh quan trọng: **`q_liteM/last.pt` là model duy nhất vừa tốt vừa có tập
held-out thật** (clean-val 320 ảnh `vc`, chưa từng nằm trong train của liteM).
Mọi thí nghiệm hậu xử lý nên chạy trên liteM + vc320, **không tốn GPU**,
rồi mới áp dụng kết luận cho liteN.

---

## Bảng ưu tiên

| # | Khuyến nghị | Chi phí | Kỳ vọng ΔLB | Rủi ro | Ưu tiên |
|---|---|---|---|---|---|
| **R1** | Khôi phục phép đo tin cậy (nộp LB + giữ liteM làm chuẩn) | 1 slot nộp | 0 (nhưng mở khoá mọi thứ khác) | thấp | **1** |
| **R2** | Khớp padding train ↔ suy luận (`rect=False`) | ~5 phút CPU | +0,0 … +0,15 | thấp | **2** |
| **R3** | Quét conf / IoU / max_det trên held-out, cố định hậu xử lý | ~10 phút CPU | +0,0 … +0,2 | thấp | **3** |
| **R5** | Lọc box 1–2 px + NMS class-agnostic IoU 0.9 | ~5 phút CPU | +0,0 … +0,1 | thấp | **4** |
| **R7** | Sửa 6 lỗi công cụ | ~30 phút người | 0 (ngăn mất giờ GPU) | thấp | **5** |
| **R6** | Chạy lại export trên `q_liteN/last.pt` | ~10 phút CPU | 0 (bắt buộc cho chung kết) | thấp | **6** |
| **R4** | Đòi lại 74.368 params từ tầng stride-32 / thử cls 47 | 1,5 – 4 giờ GPU | +0,1 … +0,4 | trung bình | **7** |
| **R8** | Làm rõ ràng buộc + đo latency ESP32-S3 | phụ thuộc BTC | quyết định hợp lệ | — | **song song** |

---

## R1. Khôi phục phép đo tin cậy

**Vấn đề:** sau liteN, không còn ảnh có nhãn nào chưa được train (F2, F3).
Không thể biết bất kỳ thay đổi nào là tiến bộ thật.

**Cách làm:**

1. **Nộp `submission_kd_v19.csv` lên LB.** Đây là phép đo held-out thật duy nhất
   còn lại (4.000 ảnh test ẩn). Ghi lại điểm, suy ra
   `offset = mAP50_val_heldout − (LB − 30)/70`.
2. **Đồng thời nộp lại một bản đối chứng** nếu còn slot: dựng từ `q_liteM/last.pt`
   với **cùng hậu xử lý** (`09_build_sub_final.py`, conf 0.0005). Cặp liteM/liteN
   cùng conf sẽ tách được phần đóng góp của 320 ảnh dữ liệu thêm + 80 epoch.
3. **Đóng băng liteM + vc320 làm "phòng thí nghiệm" offline.** Mọi tinh chỉnh
   hậu xử lý (R2, R3, R5) đo trên này, yêu cầu **cùng dấu trên cả A và B**
   (`eval_many.py --halves 1`) trước khi áp dụng cho liteN.
4. Nếu cần một model mới có holdout thật: chia lại 6.000 ảnh thành
   5.700 train / 300 holdout, train lại ~240 ep (~90 phút GPU). Chỉ làm khi
   các lever rẻ đã cạn.

**Tiêu chí chấp nhận:** có một con số offset val→LB đo được từ ≥2 submission
cùng hậu xử lý, sai khác < 0,002.

---

## R2. Khớp padding giữa train và suy luận

**Vấn đề (F1, F4):** train canvas **320×320** (~40 hàng xám mỗi phía), suy luận
**256×320** (8 hàng xám mỗi phía). Vật thể cùng scale nhưng lệch vị trí ~32 hàng.

### Hướng A — không cần GPU, làm trước

Ép suy luận dùng **full letterbox** thay vì minimum rectangle, cho tensor 320×320
khớp train.

Cơ chế: `engine/predictor.py:236` tính
`auto = same_shapes and self.args.rect and not scale_fill and pt`.
`Model.predict` ép `rect=True` (`engine/model.py:543`) ⇒ `auto=True` ⇒ pad tối thiểu.
Nhưng `args = {**self.overrides, **custom, **kwargs}` — **kwargs thắng**, nên
truyền `rect=False` tường minh sẽ tắt `auto`.

Cách làm: thêm tham số `rect` vào `detlib.predict_dir` (`solution/lib/detlib.py:16`)
và truyền xuống `model.predict(...)`. Sau đó:

```
# đo trên held-out thật của liteM
python work/eval_many.py --weights work/runs/q_liteM/weights/last.pt \
    --conf 0.0001 --iou 0.65 --imgsz 320 --rect 0 --halves 1
```

(cần thêm cờ `--rect` vào `eval_many.py`; hoặc viết một script đánh giá riêng
trong thư mục mới, không sửa file cũ).

So sánh 4 chế độ trên liteM + vc320:

| Chế độ | Tensor | Pad |
|---|---|---|
| hiện tại (`imgsz=240x320`, rect=True) | 256×320 | 8+8 |
| `imgsz=320`, rect=True | 256×320 | 8+8 (giống hệt) |
| **`imgsz=320`, rect=False** | **320×320** | **40+40 ← khớp train** |
| `imgsz=[256,320]`, rect=False | 256×320 | 8+8 |

**Tiêu chí chấp nhận:** chế độ rect=False tăng mAP50 trên **cả A và B** ≥ 0,0005.
Nếu đạt, dựng lại v19 ở chế độ đó — **thay đổi duy nhất là hậu xử lý, không cần train**.

### Hướng B — cần GPU, chỉ làm nếu Hướng A thất bại

Train thật ở canvas 256×320. Ultralytics không cho `imgsz=[h,w]` khi train
(`max_dim=1`), và `rect=True` thì tắt mosaic/mixup (thí nghiệm `q_kdC` từng thất
bại vì lý do này — **bị nhiễu**, không phải vì rect tệ).

Cách sạch: subclass trainer, override để `RandomPerspective(size=(320, 256))`
trong `v8_transforms`, giữ nguyên mosaic. Khoảng 10–15 dòng, đặt trong một file
mới ở `work/`. Khi đó canvas train = 256×320, khớp suy luận.

**Cảnh báo:** `q_kdC` (rect=True, 90 ep) đạt 0,9395 so với 0,9604 của q_kdB.
Nhưng rect=True đã **tắt mosaic và mixup** (`dataset.py:337–339`), nên không
kết luận được rect là nguyên nhân. Hướng B tránh nhiễu này bằng cách giữ mosaic.

---

## R3. Quét conf / IoU / max_det trên held-out, rồi cố định

**Vấn đề (B8):** v17 dùng conf 0.0001, v18/v19 dùng 0.0005 — chưa từng được so
sánh có kiểm soát. Ngưỡng conf thấp thường có lợi cho mAP.

**Cách làm (không GPU, ngoài lần suy luận thô đầu tiên):**

1. Chạy **một lần** suy luận thô trên vc320 với `conf=0.00005, iou=0.9, max_det=300`,
   lưu cache npz. (conf thấp hơn mọi ngưỡng sẽ quét.)
2. Viết script hậu xử lý offline nhận cache, quét lưới:
   - `conf ∈ {0.0001, 0.0003, 0.0005, 0.001, 0.003, 0.01}`
   - `iou ∈ {0.5, 0.6, 0.65, 0.7}`
   - `max_det ∈ {100, 200, 300}`
   - `min_size ∈ {1, 2, 3}` (xem R5)
3. Tính mAP50 + A/B halves cho mỗi tổ hợp. Chọn tổ hợp tốt nhất **có cùng dấu
   trên A và B**, ưu tiên tổ hợp đơn giản khi chênh < 0,0005.
4. **Cố định** tổ hợp đó cho mọi submission về sau, ghi vào một file cấu hình
   duy nhất. Từ đó mọi so sánh model mới là đối chứng sạch.

**Lưu ý:** `max_det=100` hiện chỉ ràng buộc **6/4.000 ảnh** ⇒ nâng lên 200/300
gần như chắc chắn vô hại, và có thể giúp vài ảnh nhiều vật.

**Tiêu chí chấp nhận:** tìm được tổ hợp tăng ≥ 0,001 mAP50 so với conf 0.0005 /
iou 0.65 / max_det 100 hiện tại, cùng dấu A/B. Nếu không, **giữ nguyên** và
ghi nhận rằng hậu xử lý hiện tại đã gần tối ưu.

---

## R4. Đòi lại ngân sách tham số đang lãng phí

**Vấn đề:** tầng stride-32 của backbone (lớp 7–10: Conv 56, C3k2 56, SPPF, C2PSA)
chiếm **74.368 params = 38% tổng model**, nhưng **không sinh ra box nào**
(Detect chỉ ở P2/P3/P4). Đây là khoản đầu tư lớn nhất chưa được thẩm định.

### R4a. Thử cls 47 (rẻ nhất, đã có sẵn thiết kế — chính là liteO bị huỷ)

```
MODEL=work/runs/q_liteN/weights/last.pt CUSTOM=1 BOX=24 CLS=47 BOX_DW=1 \
EPOCHS=240 LR0=0.004 NAME=q_liteP SEED=2024 DATA=work/ds_all/data.yaml \
MOSAIC=0.5 MIXUP=0.1 CLOSE=40 MSCALE=0.25 …
```

199.710 params (dư 290). Bằng chứng ủng hộ: **113 cặp FP điểm cao do nhầm
phone↔toy_car, mouse↔toy_car** (xem [05 mục 7](05_hau_xu_ly_va_file_submission.md))
— đúng loại lỗi mà head cls rộng hơn có thể sửa.

**Nhưng:** phải đo trên **held-out thật**. Vì liteN đã train cả 6.000 ảnh, chạy
liteP trên `ds_all` sẽ lại leak. Đề xuất: chạy liteP trên **ds_local** (5.680)
để vc320 vẫn held-out, chấp nhận ít dữ liệu hơn nhưng **đo được**.
Chi phí ~160 ep × 23 s ≈ 61 phút.

**Tiêu chí chấp nhận:** mAP50 trên vc320 > 0,9829 (liteM) với cùng dấu A/B.

### R4b. Giảm tầng stride-32 (kỳ vọng cao hơn, chi phí lớn hơn)

Phương án: backbone 56 → 40 kênh ở lớp 7–10, hoặc bỏ `C2PSA` (18.760 params).
Ước tính nhả được **25.000–40.000 params**, dồn sang:
- P2 neck (lớp 19: 24 → 32 kênh) — nơi recall vật nhỏ yếu nhất (0,9028 @64–256 px²)
- head cls 40 → 64+ (vượt giới hạn hiện tại)

Cần from-scratch ~280 ep (~3,5 giờ GPU) vì đổi kiến trúc backbone.
**Chỉ làm sau khi R2/R3/R5 đã cạn**, và phải có holdout thật (R1).

**Rủi ro:** tầng stride-32 + C2PSA cung cấp ngữ cảnh toàn cục; bỏ có thể giảm
độ chính xác với vật lớn hoặc bố cục phức tạp. Phải đo, không suy đoán.

---

## R5. Hai tinh chỉnh hậu xử lý rẻ tiền

Đo trên liteM + vc320 (held-out thật), không GPU.

### R5a. Nâng ngưỡng kích thước box tối thiểu

`09_build_sub_final.py:66` hiện lọc `(w > 1) & (h > 1)`.
Thực đo v19: **134 box có w ≤ 2 hoặc h ≤ 2** (v18 chỉ 23). Box 1–2 px gần như
chắc chắn là FP — không có vật thật nào trong 7 lớp ở 320×240 lại nhỏ 2 px.

Thử `min_size ∈ {2, 3, 4}`. Kỳ vọng loại ~130 FP mà không mất TP.

### R5b. NMS class-agnostic ở IoU rất cao

Sau NMS per-class hiện tại, thêm một lượt **class-agnostic** ở `IoU ≥ 0.9`
(chỉ gộp những box gần trùng khít). Thực đo v19: **2.004 cặp**, trong đó
**113 cặp cả hai đều ≥ 0,5**.

Ngưỡng 0.9 rất bảo thủ — hai vật thật khác lớp hiếm khi trùng khít đến 0.9.
Rủi ro mất TP thấp hơn nhiều so với NMS agnostic ở 0.65.

**Tiêu chí chấp nhận (cả hai):** tăng mAP50 cùng dấu A/B trên vc320.
Nếu đạt, áp dụng cho v19 — **không cần train lại**.

---

## R6. Chạy lại export trên đúng model của v19

**Vấn đề (F5, C2):** `export/out/export_meta.json` ghi
`"weights": "…/work/soups/soup_v18.pt"`. Toàn bộ `det_model.cc`,
`model_config.h`, `model_int16.tflite` đang khớp **v17/v18**, không phải v19.

```bash
bash export/run_export.sh --weights work/runs/q_liteN/weights/last.pt
```

Chi phí ~10 phút CPU (không cần GPU). Sau đó kiểm tra:
- `export_meta.json` → `weights` phải trỏ tới liteN
- `verify_int16.json` → `params_raw` phải là 196.749, Δ mAP50 ≤ 0,005
- `verify_firmware_int16.json` → decode C khớp Python
- `model_config.h` → arena, RESOLVER_SIZE, REGISTER_OPS khớp op thật

**Bắt buộc làm trước khi nộp bài chung kết.** Nếu chưa chốt weight cuối thì
khoan chạy, nhưng phải ghi rõ trong hồ sơ nộp rằng bản export hiện tại lệch model.

---

## R7. Sửa 6 lỗi công cụ (ngăn tái phạm)

Tất cả đều rẻ, không ảnh hưởng kết quả đã có. **Đề xuất, chưa sửa.**

| # | File | Lỗi | Cách sửa |
|---|---|---|---|
| 1 | `work/train_lite2.py:49` | `r.model` không tồn tại (`DetMetrics`) → crash sau `TRAIN_DONE` | bỏ dòng PARAMS, hoặc dùng `r.results_dict` / truy cập trainer qua callback |
| 2 | `work/train_lite2.py:24` | `CUSTOM` mặc định `0` → head bị dựng lại âm thầm (đã phá liteI) | đổi mặc định thành `1`; hoặc assert `isinstance(model[-1], DetectLite)` sau khi dựng |
| 3 | `work/train_lite2.py:26–27` | `IMGSZ=HxW` bị ultralytics rút gọn mà không ai biết | sau `m.train()`, đọc lại `trainer.args.imgsz` và **assert** đúng giá trị mong muốn; hoặc in cảnh báo nổi bật |
| 4 | `solution/scripts/09_build_sub_final.py:38` | cache tồn tại ⇒ bỏ qua suy luận, đổi weights không có tác dụng | ghi `sha256(weights)` + `imgsz/conf/iou` vào npz; khi đọc cache, **assert** khớp |
| 5 | `work/check_v18.py` | tên nói dối nội dung; biên dung sai 0,01; thiếu nhiều kiểm tra | viết `work/check_sub.py --path …` mới: biên đúng 320/240, đối chiếu thứ tự với `sample_submission.csv`, bắt trùng `sample_id`, `score ∈ [0,1]`, `class_id ∈ [0,6]`, intent ∈ whitelist |
| 6 | `work/lite_trainer.py:42` | `strict=False` chỉ in số lượng, không cảnh báo danh sách key missing | in danh sách key missing khi chúng **không** phủ toàn bộ head (dấu hiệu nạp lẫn lộn) |

Ngoài ra: **dọn các tham số chết** (`erasing`, `auto_augment`) khỏi lệnh train
để bảng so sánh thí nghiệm không bị nhiễu (B6).

---

## R8. Làm rõ ràng buộc với ban tổ chức + đo trên board

Ba câu hỏi **quyết định hợp lệ**, cần trả lời trước khi đầu tư thêm GPU:

1. **"Model INT8"** có chấp nhận **int16 activation + int8 weight** không?
   - Nếu CÓ: dùng `model_int16.tflite` (530 KB, mAP50 0,9710, Δ −0,0018). ✅
   - Nếu KHÔNG: INT8 thuần hiện mất **0,18–0,25 mAP50** ⇒ **13–18 điểm LB**.
     Phải đầu tư QAT per-channel activation, hoặc giữ riêng lớp conv đầu ở int16.
     Đây là rủi ro lớn nhất của vòng chung kết.

2. **"Input image tối đa 320×240"** áp dụng cho **ảnh camera** hay **tensor model**?
   - Ảnh camera: ✅ đang đúng 320×240.
   - Tensor model: hiện **256×320** (cao 256 > 240) ⇒ ⚠️.
     Cách phòng thủ: bỏ lớp ép sàn stride 32 (`max(int(stride.max()), 32)`)
     vì stride detect thật là 16 và 240 chia hết 16 ⇒ chạy được 240×320 không pad.
     Kiến trúc đã sẵn sàng; chỉ cần sửa đường suy luận/export.

3. **Đếm tham số** trước hay sau fusion BN, có tính buffer không?
   - 196.749 (thô) / 194.021 (fused) / +5.565 buffer.
   - Hiện tại an toàn mọi cách hiểu. Nhưng nếu theo R4a (cls 47 = 199.710)
     thì cách đếm **có tính buffer sẽ vượt trần** ⇒ phải hỏi trước.

4. **Đo latency thật trên ESP32-S3.** `export/README_EXPORT.md:344` tự thừa nhận
   chưa đo. int16 mất 121,7 ms/ảnh trên **x86**; ESP32-S3 @240 MHz sẽ chậm hơn
   nhiều lần. Ràng buộc chung kết ≤10 s cho cả pipeline là **chưa được chứng minh**.
   Cần benchmark sớm để biết có phải fallback sang int8 (nhanh hơn ~7×) hay không.

---

## Thứ tự thực hiện đề xuất

```
Tuần tự (không GPU):  R7 → R3 → R5 → R2A     (~1 giờ người + ~20 phút CPU)
Song song:            R1 (nộp LB)  +  R8 (hỏi BTC)
Sau khi có kết quả:   R6 (export lại, 10 phút)
Cuối cùng (GPU):      R4a (cls 47 trên ds_local, ~1 giờ)
                      R4b (đổi backbone, ~3,5 giờ) — chỉ nếu R4a hứa hẹn
```

**Nguyên tắc xuyên suốt:** từ giờ trở đi, **mỗi lần chỉ đổi một biến**, và mọi
so sánh phải thực hiện trên một tập held-out thật với hậu xử lý đã cố định.
Đây là bài học phương pháp luận lớn nhất rút ra từ chuỗi v15 → v19.