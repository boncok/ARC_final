# 08 — Model thế hệ v20: cách dựng để nhắm mAP50 > 0.99

> Tài liệu này giải thích **toàn bộ quyết định thiết kế** của vòng tối ưu sau khi
> `submission_kd_v19.csv` đạt **LB 98.49687**. Phần kết quả thực nghiệm được bổ sung
> ở mục 8 khi các run hoàn tất.
>
> Mọi file mới của vòng này đều là **file thêm mới**, không sửa file cũ:
> `configs/yolo11_p2_liteC.yaml`, `work/kd_v20.py`, `work/train_v20.py`,
> `work/v20_arch.py`, `work/v20_err.py`, `work/v20_post.py`, `work/v20_build.py`,
> `work/init_liteC.pt`, các run `work/runs/q_v20*`.

---

## 1. Bài toán mục tiêu, viết bằng số

Điểm chấm: `LB = 70 · mAP50_test + 30 · Accuracy_intent`. Intent đã đóng băng ở
`val_acc = 1.0`, nên coi `LB ≈ 70 · mAP50_test + 30`.

| Mốc | LB | mAP50_test suy ra |
|---|---|---|
| v15 | 97.92021 | 0.970289 |
| v17 | 98.33553 | 0.976222 |
| **v19 (đã nộp)** | **98.49687** | **0.978527** |
| Đích LB 99 | 99.0 | **0.985714** |
| Đích mAP50 0.99 | 99.3 | **0.990000** |

Offset val(held-out)→test đo được từ các bản nộp:

| Bản | val held-out | test | offset |
|---|---|---|---|
| v15 (liteA) | 0.9760 | 0.970289 | 0.005711 |
| v17 (soup_v18) | 0.9805 | 0.976222 | 0.004278 |
| v19 (liteN, val leak) | ≈0.9829 (ước lượng) | 0.978527 | ≈0.004373 |

⇒ **offset ổn định ≈ 0.0043**. Do đó:

- Muốn **LB > 99** cần val held-out ≈ **0.9900**.
- Muốn **mAP50_test > 0.99** cần val held-out ≈ **0.9943**.
- Hiện trạng held-out tốt nhất: **0.9829** (liteM) / 0.9830 sau khoá hậu xử lý.

Khoảng cách phải vượt: **+0.007 … +0.011 mAP50**. Đây là mức tăng rất lớn ở vùng
bão hoà — nhưng mục 2 cho thấy nó **không phải trần dữ liệu**.

---

## 2. Chẩn đoán: trần thật là 0.998, không phải 0.983

Đo trên **cùng holdout 320 ảnh** (`vc`, chưa từng train với liteM), conf 0.0001, IoU 0.65:

| Model | mAP50 | mAP50-95 | recall (mọi conf) | precision (mọi conf) | FP | recall @conf≥0.5 | FP @conf≥0.5 |
|---|---|---|---|---|---|---|---|
| **teacher YOLO11m** (40,5 MB, không ràng buộc) | **0.9981** | **0.9593** | 0.9982 | 0.8126 | **521** | 0.9943 | **10** |
| student liteM (196.749 params) | 0.9829 | 0.8803 | 0.9903 | 0.1576 | **11.982** | 0.9536 | **48** |

Per-class AP50:

| lớp | bottle | cup | phone | book | mouse | box | toy_car |
|---|---|---|---|---|---|---|---|
| teacher | 1.0000 | 0.9968 | 0.9999 | 0.9935 | 0.9997 | 1.0000 | 0.9968 |
| student | 0.9965 | 0.9847 | 0.9798 | **0.9651** | 0.9840 | 0.9960 | **0.9743** |

GT bị bỏ sót hoàn toàn (không box nào IoU≥0.5): student **22** (6 ở 64–256 px²,
9 ở 256–1k, 7 ở >1k) so với teacher **4**.

### Ba kết luận thiết kế rút ra

1. **Dữ liệu cho phép 0.998.** Khoảng trống 0.0152 là lỗi của student, không phải
   nhiễu nhãn hay trần bài toán. Vậy >0.99 khả thi về nguyên tắc.
2. **Lỗi chủ đạo là calibration của head phân loại**, không phải thiếu mức pyramid:
   student phun 11.982 FP (teacher 521) và 48 hallucination điểm ≥0.5 (teacher 10).
   Các hallucination điểm cao nằm **trên** nhiều TP trong bảng xếp hạng score nên
   kéo precision xuống sớm → mất AP đúng ở các lớp nhầm (book, toy_car, phone).
3. **Miss rải đều theo kích thước** (6/9/7), không tập trung ở vật nhỏ ⇒ thêm mức
   P1 (stride 2) **không** phải đòn bẩy đúng; đừng đốt ngân sách vào đó.

⇒ Ngân sách 200k phải dồn vào **head phân loại + hộp**, và teacher phải kèm cặp
**cả mức P2** — nơi chiếm 6.400/8.400 anchor của student.

---

## 3. Kiến trúc liteC — đòi lại 45k params đang lãng phí

Ở liteB, tầng stride-32 của backbone (lớp 7–10: Conv 56, C3k2 56, SPPF, C2PSA)
chiếm **74.368 params = 38% model** nhưng **không sinh box nào** (Detect chỉ P2/P3/P4).

Quét kiến trúc (`work/v20_arch.py`, dựng thật bằng `parse_model` + `DetectLite`,
đối chứng liteB = 196.749 khớp đúng):

| Biến thể | channels (P2,P3,P4,P5) | C2PSA | box/cls | body | head | TỔNG | |
|---|---|---|---|---|---|---|---|
| liteB (ref) | 24,32,40,56 | có | 24/40 | 173.408 | 23.341 | 196.749 | chuẩn cũ |
| A | 24,32,40,32 | có | 32/64 | 127.904 | 38.725 | 166.629 | thừa ngân sách |
| B | 24,32,40,32 | có | 40/80 | 127.904 | 52.621 | 180.525 | thừa |
| C | 32,40,48,32 | có | 32/64 | 184.180 | 41.557 | 225.737 | vượt |
| D | 24,32,40,40 | có | 40/80 | 140.960 | 52.621 | 193.581 | ứng viên |
| E | 24,32,40,32 | **bỏ** | 40/80 | 121.408 | 52.621 | 174.029 | thừa |
| G | 24,32,40,32 | có | 48/96 | 127.904 | 68.437 | 196.341 | head quá nặng |
| **H ← chọn** | **32,32,40,32** | có | **40/80** | **143.676** | **53.757** | **197.433** | ✅ |
| J | 24,32,40,32 | có | 56/112 | 127.904 | 86.173 | 214.077 | vượt |

**Vì sao H chứ không phải G:** G dồn 68k vào head nhưng để P2 neck chỉ 24 kênh —
mức chịu trách nhiệm phần lớn anchor lại mỏng nhất. H nâng P2 lên 32 (nhớ bài học
recall vật nhỏ), giữ head 53.757 (cls 80 = **2× liteB**, box 40 = 1,67×), và cắt
P5 56→32 đúng phần không dùng. Tổng 197.433, dư 2.567 so với trần.

Head vẫn depthwise-separable (`box_dw=True`) để giữ chi phí mỗi kênh thấp;
`reg_max=16` (DFL) giữ nguyên; stride detect [4,8,16] giữ nguyên nên **mọi ràng
buộc input/letterbox của pipeline cũ vẫn đúng**.

Checkpoint khởi tạo: `work/init_liteC.pt` (dựng bằng `work/build_lite_init.py` với
`YAML=configs/yolo11_p2_liteC.yaml BOX=40 CLS=80 BOXDW=1`), log xác nhận
`params 197433 … head_p 53757 stride [4,8,16]`.

---

## 4. Distillation v20 — kèm cặp cả P2, không phân kỳ

### 4.1. Vì sao KD cũ chưa đủ

- `kd_aligned` / `kd_aligned2` (dùng cho liteA…liteH) chỉ ghép **P3/P4** của student
  với P3/P4 của teacher. **P2 không có teacher head** ⇒ 76% anchor không được ép
  calibration. Đây đúng là chỗ sinh hallucination.
- `kd_aligned3` thử thêm MSE thô ở P2 (map 256ch × 80×80, projector random) →
  **phân kỳ ngay**: box 4.28, cls 7.76, val mAP = 0. Nguyên nhân: magnitude của
  MSE không chuẩn hoá lấn át detection loss (~16).

### 4.2. Thiết kế `work/kd_v20.py`

Kế thừa `KdModel2` (feature L2 có trọng số objectness teacher + **BCE class-logit**
ở P3/P4), cộng thêm term P2 **chuẩn hoá cosine**:

```python
s = F.normalize(p2_proj(student_P2), dim=1)     # (n,256,h,w) -> đơn vị theo kênh
t = F.normalize(teacher_layer2.detach(), dim=1)
term = (1 - (s*t).sum(1)).mean() * dis_p2       # bị chặn trong [0, 2*dis_p2]
```

Chuẩn hoá theo trục kênh làm term **bị chặn**, nên `dis_p2=0.5` an toàn hơn nhiều
so với MSE thô ×1.0. Projector `Conv1×1(32→256) + ReLU + Conv1×1(256→256)` =
74.240 params **chỉ tồn tại lúc train**, không tính vào ngân sách 200k và không
được lưu vào student checkpoint.

Cấu hình chạy: `dis=2.0` (feature P3/P4), `dis_cls=2.0` (**gấp 4 lần** mức 0.5 của
liteA–H, vì đích chính là calibration), `dis_p2=0.5`, `t_p2_idx=2`
(C3k2 stride-4 của teacher, cùng lưới 80×80 với student P2 ở input 320).

### 4.3. Kiểm chứng trước khi đốt GPU

Smoke 2 epoch × 15% dữ liệu (`work/runs/q_v20a_smoke`):

| ep | box | cls | dfl | dis |
|---|---|---|---|---|
| 1 | 3.465 | 5.161 | 4.374 | 2.513 |
| 2 | 3.440 | 4.826 | 4.230 | 2.147 |

Loss giảm đều ở cả 4 thành phần, không có thành phần nào nổ — khác hẳn chữ ký
phân kỳ của kd_aligned3. Log xác nhận ghép tầng đúng:
`[kd-v20] P2 cosine KD student_l=19 teacher_l=2 ch 32->256 grid=(80,80)`.

Một lỗi đã bắt và sửa trong smoke: EMA của ultralytics deepcopy wrapper với
`teacher_model=None`; hook P2 phải guard `if self.teacher_model is not None`
(giống lớp nền), nếu không `save_model()` ném AttributeError ở epoch đầu.

---

## 5. Hậu xử lý khoá bằng đo lường, không bằng phỏng đoán

Quét 192 tổ hợp trên **holdout thật** (liteM + vc320), 2 chế độ letterbox
(`work/v20_post.py`):

| Chế độ | Tensor | mAP50 tốt nhất |
|---|---|---|
| `pad8`: imgsz [240,320], rect=True (pipeline hiện tại) | 256×320, 8+8 hàng xám | **0.9830** |
| `pad40`: imgsz 320, rect=False (khớp canvas train) | 320×320, 40+40 hàng xám | 0.9828 |

Tổ hợp thắng: **conf 0.0001 · NMS IoU 0.70 · max_det 100 · min side >1px · pad8**,
A 0.9808 / B 0.9851 — **cùng dấu** trên cả hai nửa so với cấu hình v19
(0.98217; A 0.9796 / B 0.9847).

Ba giả thuyết bị **bác bỏ** bằng chính phép quét này:
1. "Khớp padding train (40 hàng) sẽ tốt hơn" → sai, pad40 kém hơn pad8.
2. "NMS class-agnostic IoU 0.9 loại 113 cặp FP điểm cao sẽ tăng mAP" → không đổi
   ở conf thấp (các cặp đó nằm cuối bảng xếp hạng).
3. "Nâng max_det / lọc box 1–2px sẽ giúp" → không đổi ở conf 0.0001.

⇒ Đòn bẩy hậu xử lý chỉ còn **+0.0008**; phần việc thật nằm ở model.
Cấu hình thắng được đóng băng trong `work/v20_build.py` (CONF=0.0001, IOU=0.70,
MAX_DET=100, MIN_SIDE=1), kèm **hash sha256 của weight trong cache** để không thể
âm thầm dựng submission từ model cũ — vá đúng bẫy đã nêu ở báo cáo v19.

---

## 6. Giao thức đo của vòng v20 (khắc phục leak của v19)

| Thành phần | Quyết định |
|---|---|
| Tập train thí nghiệm | `work/ds_local` (5.680 ảnh) — **vc320 giữ làm held-out thật** |
| Tập val trong train | `images/vc` (320) → `best.pt` chọn trên dữ liệu chưa thấy |
| Tiêu chí chấp nhận | tăng mAP50 **cùng dấu trên A và B** (`--halves 1`) |
| Hậu xử lý | khoá ở mục 5, không đổi giữa các so sánh |
| Mỗi lần đổi | **một biến** (kiến trúc, hoặc KD, hoặc lịch) |
| Polish cuối | chỉ sau khi recipe thắng trên holdout, mới train thêm trên `ds_all` (6.000) và chấp nhận leak cho bản nộp |

Đây là sửa trực tiếp ba lỗi phương pháp của v19 (F1/F2/F3 trong README):
không còn so số leak với số held-out, không còn đổi conf lẫn model cùng lúc,
và không còn tuyên bố "native 240×320" khi ultralytics rút gọn về 320.

---

## 7. Lộ trình run

| Run | Nội dung | GPU dự kiến |
|---|---|---|
| `q_v20a_smoke` | 2 ep × 15% — kiểm chứng KD | ~1 phút ✅ |
| **`q_v20a`** | liteC from-scratch, 300 ep, MuSGD lr 0.01 cos→0.01, seed 2024, mosaic 0.5 / mixup 0.1 / close 30, KD v20, ds_local | ~3,8 giờ 🔄 |
| soup nội bộ `q_v20a` | greedy soup best/last/epoch* (cùng kiến trúc) | ~5 phút |
| `q_v20b` (nếu thắng) | polish 120 ep từ soup trên `ds_all`, lr 0.004 | ~50 phút |
| dựng `submission_kd_v20.csv` | `work/v20_build.py` + hậu xử lý khoá | ~3 phút |

Tham số huấn luyện đầy đủ của `q_v20a` xem `work/runs/q_v20a/args.yaml`;
driver `work/train_v20.py` (env: MODEL/EPOCHS/NAME/LR0/SEED/DATA/BOX/CLS/BOXDW/
DIS/DISCLS/DISP2/MOSAIC/MIXUP/CLOSE/SAVE_PERIOD/SMOKE).

---

## 8. Kết quả thực nghiệm

### 8.1. `q_v20a` — liteC from-scratch 300 ep (hoàn tất)

Thời gian: **9.717,6 s = 2,70 giờ** (32,4 s/epoch — nhanh hơn ước tính 57 s vì
steady-state đạt ~2,9 it/s sau warmup). Không crash, không phân kỳ.

Trainer-val trên `vc` (held-out thật, conf 0.01): plateau ep 274–300 ở
**0,9848–0,9856**; tốt nhất theo mAP50 là **ep287 = 0,98556**; `best.pt` = ep274
(chọn theo fitness 0,1·mAP50+0,9·mAP50-95, lệch mục tiêu như đã nêu ở B9 của báo cáo v19).

Đo bằng **hậu xử lý đã khoá** (conf 0.0001, IoU 0.70), `eval_many --halves 1`:

| Checkpoint | mAP50 | mAP50-95 | A | B | box/320 ảnh |
|---|---|---|---|---|---|
| liteM/last (chuẩn cũ) | 0.9829 | 0.8814 | 0.9807 | 0.9851 | 15.529 |
| v20a/best (ep274) | 0.9839 | 0.8815 | 0.9851 | 0.9827 | 19.931 |
| v20a/epoch280 | 0.9841 | 0.8820 | 0.9851 | 0.9831 | 19.688 |
| **v20a/epoch290** | **0.9851** | 0.8826 | 0.9863 | 0.9838 | 19.385 |
| v20a/last (ep300) | 0.9850 | 0.8830 | 0.9863 | 0.9836 | 19.117 |

**+0,0022 so với liteM** trên cùng giao thức. Hai giao thức độc lập (trainer-val
conf 0.01 và eval conf 0.0001) cùng cho mức tăng ≈ +0,0015…+0,0022 ⇒ tăng thật,
không phải nhiễu của một phép đo.

**Nhưng chưa đạt tiêu chí cùng dấu A/B:** A +0,0056, B −0,0013. Độ lớn lệch nhau
4× nên nghiêng về tăng thật, song phải ghi nhận đây là điểm chưa sạch của bằng chứng.

### 8.2. Chẩn đoán lại sau v20a (`work/v20_err.py`)

| Chỉ số | liteM | v20a/last | teacher |
|---|---|---|---|
| recall (mọi conf) | 0.9903 | **0.9938** | 0.9982 |
| GT bỏ sót | 22 | **14** | 4 |
| FP @conf≥0.5 | 48 | **41** | 10 |
| FP đuôi (mọi conf) | 11.982 | 15.312 ❌ | 521 |
| AP50 book | 0.9651 | 0.9673 | 0.9935 |
| AP50 cup | 0.9847 | 0.9797 ❌ | 0.9968 |
| AP50 phone | 0.9798 | **0.9844** | 0.9999 |
| AP50 toy_car | 0.9743 | **0.9835** | 0.9968 |

⇒ Kiến trúc + KD v20 **sửa đúng đích**: recall và các lớp nhầm cải thiện.
Hai vấn đề còn lại: **book** (lớp yếu nhất, −0,026 so teacher) và **đuôi FP tăng**
(calibration điểm thấp vẫn kém), cùng **cup thoái lui**.

### 8.3. Soup nội bộ (`work/soups/soup_v22.pt`)

Greedy soup trên {ep290, last, ep280, ep270, best} với conf 0.0001 / IoU 0.70:
`BEST ['epoch290.pt'] [1] 0.9851` — **không cải thiện**, soup_v22 = weight của ep290.
Khớp lịch sử dự án: soup trong cùng lineage hầu như không ăn.

### 8.4. `q_v20b` — fine-tune KD mạnh hơn (hoàn tất, **thắng rõ**)

Từ `soup_v22` (=ep290), 160 ep, lr 0.005, seed 777, **dis_cls 4.0**, **dis_p2 1.0**,
aug nhẹ (mosaic 0.3 / mixup 0.05 / close 20 / scale 0.5), `ds_local`.
Thời gian 5.056 s ≈ 84 phút (31,6 s/ep).

| Checkpoint | mAP50 | mAP50-95 | A | B | box/320 ảnh |
|---|---|---|---|---|---|
| v20a/epoch290 (cha) | 0.9851 | 0.8826 | 0.9863 | 0.9838 | 19.385 |
| v20b/epoch140 | 0.9876 | 0.8947 | 0.9892 | 0.9861 | 17.183 |
| v20b/epoch150 | 0.9885 | 0.8964 | 0.9895 | 0.9874 | 15.809 |
| **v20b/best = last** | **0.9887** | **0.8974** | **0.9895** | **0.9878** | **15.346** |

**+0.0036 so v20a, +0.0058 so liteM; cùng dấu trên cả A và B** ⇒ đạt tiêu chí
chấp nhận. mAP50-95 cũng nhảy +0.0148 ⇒ chất lượng hộp cải thiện thật, không chỉ ngưỡng.

Cơ chế đúng như chẩn đoán: ép BCE class-logit về sigmoid teacher với trọng số 4.0
đã **sửa calibration** — số box phun ra giảm 19.385 → 15.346 (đuôi FP co lại),
trong khi recall giữ nguyên. Đây là bằng chứng trực tiếp cho giả thuyết
"lỗi chủ đạo là calibration, không phải thiếu pyramid".

### 8.5. Soup v23 và `q_v20c`

Soup {last, ep150, ep140, ep130, ep120} → `BEST ['last.pt','epoch150.pt'] [1,1]`
= **0.9887 / 0.8967** (A 0.9896 / B 0.9877). Giữ mAP50, mAP50-95 nhỉnh kém 0.0007;
dùng làm điểm khởi đầu cho run kế vì trung bình trọng số có tác dụng chính quy hoá nhẹ.

`q_v20c` (hoàn tất): từ soup_v23, 160 ep, lr 0.003, seed 4242, cùng dis_cls 4.0 /
dis_p2 1.0, aug nhẹ hơn nữa (mosaic 0.2 / mixup 0.03 / scale 0.4), `ds_local`.
5.000 s ≈ 83 phút.

| Checkpoint | mAP50 | mAP50-95 | A | B |
|---|---|---|---|---|
| v20c/epoch120 | 0.9885 | 0.9030 | 0.9893 | 0.9879 |
| v20c/best | 0.9880 | 0.9033 | 0.9889 | 0.9871 |
| v20c/last | 0.9881 | 0.9032 | 0.9889 | 0.9872 |

**mAP50 không tăng** (plateau ≈ 0.9885–0.9887) nhưng **mAP50-95 +0.0059** ⇒
giai đoạn này cải thiện chất lượng hộp chứ không thêm phát hiện đúng. Kết luận:
lịch KD mạnh đã bão hoà ở mAP50 ≈ 0.9887 với 5.680 ảnh.

### 8.6. Soup chéo run `soup_v24` — đòn bẩy cuối cùng trước polish

Greedy soup trên {v20b/last, v20b/ep150, v20c/ep120, v20c/last, v20c/best}
(cùng kiến trúc liteC nên trộn được):

```
BEST ['last.pt'(v20b), 'epoch120.pt'(v20c)] weights [1, 2]
     0.9896 / 0.9013   A 0.9888  B 0.9906
```

**0.9896 held-out** — lần đầu tiên soup có ích trong toàn bộ dự án, vì hai run
khác seed/lịch nên nằm ở hai điểm hơi khác nhau của cùng basin.
Chỉ còn cách mốc val 0.9900 (≈ LB 99) **+0.0004**.

### 8.7. `q_v20d` — polish toàn bộ dữ liệu (bản nộp cuối)

Từ `soup_v24`, **120 ep trên `ds_all` (6.000 ảnh)**, lr 0.003, seed 909,
dis_cls 4.0 / dis_p2 1.0, aug nhẹ. Thêm 320 ảnh (+5,6% dữ liệu) là đòn bẩy cuối
chưa dùng tới trong vòng này.

**Đánh đổi có chủ đích:** `ds_all` chứa vc nên bản thân q_v20d **không đo được
held-out**; con số kiểm chứng của recipe là **0.9896 của soup_v24** (cha trực tiếp).
Đây là thực hành chuẩn (validate recipe trên holdout, rồi train cuối trên toàn bộ
dữ liệu) — khác lỗi của v19 là *so sánh* số leak với số held-out như nhau.
Chọn `last.pt`, không `best.pt`, vì val của ds_all là mon ⊂ train.

*( kết quả q_v20d + số liệu bản nộp `submission_kd_v20.csv` bổ sung tại đây )*

### 8.8. `q_v20d` hoàn tất — bản nộp `submission_kd_v20.csv`

120 ep trên `ds_all`, 3.960 s ≈ 66 phút. Tham số kiểm chứng lại từ checkpoint:
**197.433**, head `DetectLite`, stride [4,8,16] ✅ dưới trần 200.000.

Dựng bằng `work/v20_build.py` (hậu xử lý khoá):
```
raw: 282065 dets / 4000 imgs
post: 160833 dets (40.2/img) @ conf=0.0001 iou=0.7 max_det=100
```

Validate bằng `work/v20_check.py` (biên chính xác, không dung sai):
```
rows 8000 det 4000 intent 4000
boxes 160833 >=0.5 25402 oob 0 degenerate 0 empty_img 0 max_per_img 100
intent {LIST 800, EXIST 800, COUNT 800, OUT_OF_SCOPE 798, LOCATION 802}
PASS: all structural checks ok
```

| Chỉ số | v19 | **v20** |
|---|---|---|
| Model | liteB 196.749 | **liteC 197.433** |
| Box tổng | 91.163 | 160.833 (conf thấp hơn 5×) |
| Box ≥0.5 | 25.172 | **25.402** |
| Score trung vị | 0.00432 | 0.00062 |
| Val held-out của recipe | 0.9829 (liteM) | **0.9896 (soup_v24)** |

Số box ≥0.5 tăng nhẹ trong khi tổng box tăng nhiều ⇒ phần thêm nằm ở đuôi
conf thấp (đuôi mAP), đúng thiết kế; phần phát hiện tự tin không đổi chiều hướng tốt.

### 8.9. Chẩn đoán cuối trên `soup_v24` (held-out thật)

| Chỉ số | liteM | v20a | **soup_v24** | teacher |
|---|---|---|---|---|
| mAP50 | 0.9829 | 0.9851 | **0.9896** | 0.9981 |
| recall (mọi conf) | 0.9903 | 0.9938 | **0.9960** | 0.9982 |
| GT bỏ sót | 22 | 14 | **9** | 4 |
| FP @conf≥0.5 | 48 | 41 | **37** | 10 |
| AP50 book | 0.9651 | 0.9673 | **0.9796** | 0.9935 |
| AP50 cup | 0.9847 | 0.9797 | **0.9855** | 0.9968 |
| AP50 phone | 0.9798 | 0.9844 | **0.9884** | 0.9999 |
| AP50 toy_car | 0.9743 | 0.9835 | **0.9864** | 0.9968 |

Mọi lớp đều tiến; book vẫn là lớp xa teacher nhất (−0.014) — dư địa còn lại nằm
ở đó và ở đuôi FP (11.372 so teacher 521).

Tham khảo **có leak, không dùng để tuyên bố**: q_v20d/last đo trên vc (đã nằm trong
train của nó) = 0.9924 / 0.9126. Con số này chỉ cho thấy run cuối không suy giảm;
giá trị kiểm chứng của recipe vẫn là **0.9896**.

### 8.10. Ước lượng LB và trả lời thẳng câu hỏi ">0.99"

```
val held-out kiểm chứng      = 0.9896  (soup_v24, chế độ 5.680 ảnh)
bước polish +320 ảnh/120 ep  = chưa đo được (không còn holdout); lịch sử +0.000…+0.002
offset val→test              = 0.0043  (chốt từ 3 bản nộp thật)
⇒ mAP50_test ≈ 0.9853…0.9873  ⇒  LB ≈ 98.97…99.11
```

- **LB > 99: khả thi, nằm ngay ngưỡng**, nhưng phải nộp mới biết chính xác.
- **mAP50_test > 0.99 (tức LB ≈ 99.3): KHÔNG đạt được trong vòng này.**
  Nó đòi val held-out ≈ 0.9943, trong khi trần đo được của recipe là 0.9896 và
  trần tham khảo của teacher không ràng buộc là 0.9981. Khoảng trống còn lại
  (~0.004–0.008) nhiều khả năng là **dung lượng head dưới 200k** và đuôi FP
  calibration — không phải thứ thêm epoch hay thêm 320 ảnh lấp được.
  Hướng còn lại nếu muốn đuổi tiếp: head cls rộng hơn nữa (phải cắt body sâu hơn,
  xem biến thể G/J của mục 3), KD mức P2 mạnh hơn nữa, hoặc ensemble-weight soup
  đa seed từ scratch (mỗi seed ~2,7 giờ).

### 8.11. Tổng kết chuỗi quyết định của v20

| Bước | Đòn bẩy | Δ val held-out |
|---|---|---|
| liteM (chuẩn v19) | — | 0.9829 |
| khoá hậu xử lý (conf 0.0001, IoU 0.70) | đo lường, 0 GPU | +0.0001…+0.0008 |
| liteC + KD v20 (P2 cosine, dis_cls 2) | kiến trúc + KD | +0.0022 → 0.9851 |
| fine-tune dis_cls 4 / dis_p2 1 | calibration | +0.0036 → 0.9887 |
| tiếp 160 ep lr thấp | bão hoà mAP50, +hộp | +0.0000 (mAP50-95 +0.0059) |
| soup chéo 2 run | weight averaging | +0.0009 → **0.9896** |
| polish 6.000 ảnh | dữ liệu | chưa đo (bản nộp) |

Tổng tăng kiểm chứng: **+0.0067 mAP50 held-out** so với model của v19,
đạt được bằng **4 run GPU (~6,6 giờ)** + các phép quét CPU, không đụng dữ liệu gốc.

### 8.12. Hiệu chuẩn lại bằng LB thật của v20 (98.82758)

Bản nộp v20 cho **LB 98.82758** → mAP50_test = 0.983251, thấp hơn khoảng ước lượng
98.97–99.11 ở mục 8.10. Offset val→test nở từ 0.0043 lên **0.00635**. Hai giả thuyết
(vc320 cháy qua nhiều lần chọn model; bước polish 6.000 ảnh hại tổng quát hoá) và
phép phân định bằng `submission_kd_v21.csv` (soup_v24 **chưa polish**) được trình bày
ở [09_int8_v2.md mục 1](09_int8_v2.md). Từ đây mọi quy đổi LB phải dùng khoảng
offset 0.0043–0.0063 (biên ±0.14 điểm), và mục tiêu >99 đòi val vc ≈ 0.9920.

### 8.13. `q_v20e` (dis_cls 8 / dis_p2 2) và soup_v25 — plateau xác nhận

160 ep từ soup_v24, lr 0.004, seed 31415. Kết quả hậu xử lý khoá:

| Checkpoint | mAP50 | mAP50-95 | A | B |
|---|---|---|---|---|
| v20e/best | **0.9897** | 0.9041 | 0.9887 | 0.9908 |
| v20e/last | 0.9895 | 0.9042 | 0.9888 | 0.9904 |
| v20e/epoch150 | 0.9895 | 0.9043 | 0.9892 | 0.9900 |

Soup chéo {v20e/last, v20e/ep150, v20b/last, v20c/ep120, soup_v24} →
`BEST ['soup_v24.pt'] [1] 0.9896` — **không ăn thêm**.

⇒ Tăng trọng số KD lên 8/2 **không vượt plateau 0.9896–0.9897**. Chẩn đoán còn lại:
mọi lớp còn kém teacher ~0.01 và đuôi FP vẫn ~20× teacher ⇒ nút thắt là **dung lượng
head**, không phải trọng số KD. Đòn bẩy kế: head cls 96 (kiến trúc **liteD**,
197.657 params, `configs/yolo11_p2_liteD.yaml`) train **from-scratch với KD mạnh
ngay từ đầu** (`q_v20f`, 300 ep, seed 777) rồi **soup đa seed** — hai thứ chưa thử.

### 8.14. `q_v20f` / `q_v20f2` (liteD, cls 96) — **kết quả âm tính**

From-scratch liteD 300 ep bị gián đoạn ở ep98 (người dùng thay ổ cứng), chạy tiếp
220 ep từ `last.pt` dưới tên `q_v20f2` (lr 0.006, seed 777, KD 4/1/2).
Tổng tương đương 318 ep. Kết quả hậu xử lý khoá:

| Checkpoint | mAP50 | mAP50-95 | A | B |
|---|---|---|---|---|
| liteD best | 0.9845 | 0.8839 | 0.9848 | 0.9845 |
| liteD last | **0.9851** | 0.8852 | 0.9858 | 0.9846 |
| liteD ep200 | 0.9848 | 0.8841 | 0.9852 | 0.9847 |

**Thua liteC (0.9896–0.9897) khoảng 0.0045.** Diễn giải: cắt tầng stride-32 từ 32
xuống 24 lấy mất ngữ cảnh toàn cục nhiều hơn phần lợi của cls 96; đồng thời KD mạnh
ngay từ epoch 0 có thể đã ràng buộc quá sớm quá trình học biểu diễn. (Soup chéo liteD ×
liteC **không thể** vì khác kiến trúc — chỉ soup nội bộ liteD, và nó không vượt 0.9851.)

⇒ **Chốt FP32 cuối cùng = nhánh liteC**, điểm cao nhất đo được là
`q_v20e/best.pt` = **0.9897 / 0.9041** (A 0.9887 / B 0.9908), ngang soup_v24
(0.9896). Mọi đòn bẩy đã thử (dung lượng head ↑, trọng số KD ↑, lịch dài ↑, soup nội
bộ + chéo, thêm 320 ảnh) đều plateau ở vc ≈ 0.9896–0.9897.

**Kết luận trung thực cho mục tiêu >99:** với offset val→test 0.0064 đã hiệu chuẩn
bằng 3 bản nộp thật, vc 0.9897 ⇒ test ≈ 0.9833 ⇒ **LB ≈ 98.83**. Muốn LB 99 cần
vc 0.9921 — **không đòn bẩy nào trong ngân sách 200k params / 6.000 ảnh đạt được**
ở vòng này. Trần thực nghiệm của dự án nằm quanh **LB 98.8–98.9**; phần còn lại
chuyển sang mục tiêu INT8 (giữ ≥90 sau lượng tử).

---

## 9. Giới hạn đã biết, nói trước

1. **Không hứa >0.99.** Khoảng cách +0.007…+0.011 nằm ngoài mọi mức tăng từng đo
   được trong dự án (lớn nhất là +0.0156 của bước rebalance liteA). Vòng này đánh
   vào đúng chỗ chẩn đoán được (head + calibration + P2 KD), nhưng kết quả phải
   đo chứ không suy đoán.
2. **Teacher không bị ràng buộc 200k** nên 0.9981 là trần tham khảo, không phải
   trần đạt được của student. Khoảng trống teacher–student một phần là dung lượng
   không thể lấp đầy dưới 200k.
3. **INT8/latency chưa giải quyết.** Nếu chung kết bắt buộc INT8 thuần, mọi cải
   thiện FP32 ở đây có thể bị lượng tử hoá ăn mất (INT8 PTQ hiện mất 0.25 mAP50).
   Xem R8 của [07_khuyen_nghi_uu_tien.md](07_khuyen_nghi_uu_tien.md).
4. **Một training một lúc** (bài học RAM của v15); không chạy song song để rồi
   chết cả hai như q_liteB/q_liteC từng gặp.