# 04 — Dữ liệu, các split, và giao thức đo lường

Đây là phần **quan trọng nhất về mặt phương pháp luận**. Ba trong năm phát hiện lớn
của báo cáo (F1, F2, F3) nằm ở đây. Mọi con số đều được đếm lại trực tiếp trên đĩa.

---

## 1. Nguồn dữ liệu gốc

| Nguồn | Số ảnh | Nhãn | Vai trò |
|---|---|---|---|
| `qual_ds/images/train` | 5.400 | có | tập train vòng loại |
| `qual_ds/images/val` | 600 | có | tập val vòng loại |
| `data/test/images` | **4.000** | **không** (ẩn) | tập chấm LB |
| Câu hỏi intent train | 6.000 | có | cân bằng 1.200/lớp |
| Câu hỏi intent test | 4.000 | không | chấm Accuracy |

Đã kiểm chứng bằng cách đọc header PNG: **cả 4.000 ảnh test đều đúng 320×240**,
không có ngoại lệ. Điều này quan trọng vì nó bảo đảm `same_shapes=True` trong mọi
batch suy luận (xem mục 5).

Tổng dữ liệu có nhãn dùng được: **6.000 ảnh**.

---

## 2. Hai dataset dẫn xuất

### 2.1. `work/ds_local` — dùng cho liteA … liteM

```
work/ds_local/
├── images/train/  5.680   = 5.400 (qual train) + 280 (lấy từ qual val)
├── images/vc/       320   = 320 ảnh còn lại của qual val  ← "clean val"
├── images/mon/       92   ⊂ images/train                 ← monitor
├── images/val/        0   (thư mục rỗng)
└── data.yaml:  train: images/train   val: images/vc
```

`val_clean.txt` (320 dòng, nằm ở
`egde-ai-challenge-2026-lan-2-qualifiers/QUALIFIER_SOLUTION/data/val_clean.txt`)
**trùng khớp hoàn toàn** với `ds_local/images/vc` — đã kiểm chứng: `clean == vc → True`.

### 2.2. `work/ds_all` — dùng cho liteN (và liteO)

Sinh bởi `work/make_ds_all.py`. Cơ chế: **hardlink** (`os.link`, fallback `copy2`)
từ `ds_local`, gộp `train` + `vc` thành một tập train duy nhất:

```python
for split in ["train", "vc"]:            # dòng 8
    for f in (SRC / f"images/{split}").iterdir():
        dst = DST / "images/train" / f.name
```

và `data.yaml` ghi (dòng 37–48):

```yaml
path: …/work/ds_all
train: images/train      # 6.000
val: images/mon          # 92  ← CẢNH BÁO: mon ⊂ train
```

Chính comment trong session đã ghi rõ: *"val bị leak vì mon ⊂ train, nên chỉ dùng
cho polish cuối, không để chọn best"*. **Người viết code biết rõ điều này.**
Nhưng tin nhắn tổng kết cuối session lại mô tả mon là *"92 ảnh, chưa từng train"* /
*"hoàn toàn held-out"* — **mâu thuẫn với chính code của mình**.

Kết quả đếm thực tế:

```
ds_all:  mon = 92    train = 6.000    mon ∩ train = 92      ← 100% leak
ds_local: mon ∩ train = 92    mon ∩ vc = 0    train ∩ vc = 0
ds_all/images/train  ==  ds_local train ∪ vc   → True (6.000)
clean_val (320) ∩ ds_all train = 320           ← 100% leak
clean_val (320) ∩ ds_local train = 0           ← held-out thật
```

---

## 3. Ma trận leak: số nào tin được?

| Model | Tập train | clean-val 320 (`vc`) | mon 92 |
|---|---|---|---|
| `soup_v18` (= v17) | ds_local | ✅ **held-out** → 0,9805 | ❌ đã thấy → 0,9774 |
| `q_liteK` best (= v18) | ds_local | ✅ **held-out** → 0,9825 | ❌ đã thấy → 0,9865 |
| `q_liteM` last | ds_local | ✅ **held-out** → 0,9829 | ❌ đã thấy → 0,9888 |
| **`q_liteN` last (= v19)** | **ds_all** | ❌ **đã thấy** → 0,9851 | ❌ đã thấy → 0,9888 |
| `q_liteI` (không hợp lệ) | ds_local | ✅ held-out → 0,9843 | ❌ đã thấy |

### Kết luận thẳng thắn

1. **0,9851 của liteN không phải số held-out.** Nó đo trên 320 ảnh mà liteN đã train
   240 epoch. Không được so trực tiếp với 0,9825 / 0,9829.
2. **0,9888 trên mon không phải phép kiểm chứng độc lập** cho bất kỳ model nào,
   vì mon ⊂ train của tất cả các run. Lập luận cuối session
   ("liteN = liteM = 0,9888 trên mon ⇒ phần tăng trên clean-val là do đã thấy ảnh")
   đi đến **kết luận đúng nhưng dựa trên bằng chứng sai**. Hai số bằng nhau trên một
   tập mà cả hai model đều đã học không nói lên điều gì về tổng quát hoá.
3. **Sau liteN, không còn một ảnh có nhãn nào chưa từng được train.**
   `ds_all` = toàn bộ 6.000. Muốn có holdout thật phải train lại một candidate
   với split mới, hoặc dùng LB làm trọng tài.
4. Việc chọn `last.pt` thay `best.pt` cho liteN là **đúng**: `best.pt` được chọn theo
   fitness trên `images/mon` ⊂ train, tức chọn trên dữ liệu đã thấy.
   (Với liteN, `best.pt` = epoch 216, `last.pt` = epoch 240; chênh mAP50 chỉ 0,0001.)

### Ước lượng trung thực cho liteN

Có một phép hiệu chỉnh thô, **chỉ mang tính tham khảo**:

- liteM: mon (đã thấy) 0,9888 − clean-val (chưa thấy) 0,9829 = **gap 0,0059**.
- Nếu liteN có gap memorization tương tự, thì held-out thật của liteN
  ≈ 0,9888 − 0,0059 = **0,9829** — tức **bằng liteM**.

Giả định này yếu vì mon và vc là hai tập ảnh khác nhau (độ khó khác nhau), và liteN
train nhiều hơn 80 epoch nên gap có thể lớn hơn. Nhưng nó **phù hợp** với khoảng
kỳ vọng LB 98,45–98,6 mà session đưa ra:

```
LB 98,45 → mAP50_test = (98,45 − 30)/70 = 0,97786
LB 98,60 → mAP50_test = 0,98000
với offset val→test ≈ 0,0043…0,0057  ⇒  val trung thực ≈ 0,9822…0,9857
```

**Khuyến nghị:** coi liteN ≈ liteM về chất lượng thật, và coi v19 là một bản nộp
**thăm dò** để chốt hệ số val→LB, không phải một bước tiến đã được chứng minh.

---

## 4. Giao thức đo clean-val (`work/eval_many.py`)

```bash
python work/eval_many.py --weights a.pt b.pt … \
  --conf 0.0001 --iou 0.65 --imgsz 240x320 --halves 1
```

Cơ chế:
1. Nạp ground truth từ `qual_ds/images/val` + `qual_ds/labels/val` qua
   `04_eval_q.py::load_gt` (script vòng loại, tái sử dụng).
2. Lọc theo `val_clean.txt` → còn **320 ảnh** (`eval_many.py:25`).
3. Chia đôi **xen kẽ theo thứ tự sorted**: `A = files[0::2]`, `B = files[1::2]`
   (dòng 28) → 160 ảnh mỗi nửa.
4. `detlib.predict_dir(w, IMG, imgsz=[240,320], conf, iou, tta=False, max_det=100)`
   (dòng 34) — batch 8, device xpu:0.
5. Tính mAP50 / mAP50-95 toàn tập và **riêng từng nửa A, B**.

### Vì sao chia đôi A/B là một thiết kế tốt

Đây là công cụ chống overfit vào 320 ảnh val: một cải thiện chỉ được coi là thật
nếu nó **cùng dấu trên cả hai nửa**. Session đã dùng đúng nguyên tắc này khi đánh
giá soup `p2s_a` (A 0,9481 vs 0,9462; B 0,9511 vs 0,9502).

Áp dụng vào chuỗi lite:

| Model | mAP50 | A | B | Chênh A−B |
|---|---|---|---|---|
| soup_v18 | 0,9805 | 0,9783 | 0,9829 | −0,0046 |
| liteK best | 0,9825 | 0,9822 | 0,9829 | −0,0007 |
| liteM last | 0,9829 | 0,9804 | 0,9854 | −0,0050 |
| liteN last | 0,9851 | 0,9838 | 0,9865 | −0,0027 |

liteK → liteM: A **giảm** 0,0018, B **tăng** 0,0025 ⇒ **không cùng dấu** ⇒ theo
chính tiêu chí của nhóm, mức tăng +0,0004 này **không phải cải thiện thật**.
Đây là bằng chứng độc lập củng cố kết luận ở mục 3.

### Tham số đo không khớp tham số nộp

| | `eval_many` | trainer-val (`results.csv`) | dựng submission |
|---|---|---|---|
| conf | 0.0001 (hoặc 0.0005) | **0.01** | **0.0005** |
| IoU NMS | 0.65 | **0.7** | 0.9 rồi 0.65 |
| max_det | 100 | 100 | 300 → 100 |
| Tensor thực | 256×320 | 256×320 | 256×320 |

⇒ **Không được so mAP50 trong `results.csv` với mAP50 của `eval_many`.**
liteN ep240: `results.csv` 0,98182 nhưng `eval_many` 0,9851.

---

## 5. Toán học letterbox/stride — vì sao "240×320 native" không xảy ra

Phần này giải thích chính xác kích thước tensor ở từng chế độ. Tất cả đều suy ra
từ mã ultralytics 8.4.198 **đã cài trong venv** (đường dẫn dẫn chiếu bên dưới).

### 5.1. Stride của model

`DetectionModel` tính stride bằng forward thử nghiệm (`nn/tasks.py:551`):
`m.stride = [s / x.shape[-2] for x in forward(zeros(1,3,256,256))]` với `s=256`.
Detect ở lớp [19,22,25] có stride thực **[4, 8, 16]** ⇒ `model.stride.max() = 16`.

Nhưng **hai đường dùng hai giá trị khác nhau**:

| Đường | Mã | Stride dùng |
|---|---|---|
| **Train** | `engine/trainer.py:360`: `gs = max(int(self.model.stride.max()), 32)` | **32** (bị ép sàn 32) |
| **Predict** | `nn/backends/pytorch.py:68`: `self.stride = max(int(model.stride.max()), 32)` | **32** (bị ép sàn 32) |

Cả hai đều ép sàn 32 dù model chỉ cần bội số của 16. Đây là gốc của mọi rắc rối dưới đây.

### 5.2. Train: `IMGSZ=240x320` bị rút gọn thành 320

`engine/trainer.py:361`:
```python
self.args.imgsz = check_imgsz(self.args.imgsz, stride=gs, floor=gs, max_dim=1)
```

`utils/checks.py:267–276`:
```python
if len(imgsz) > max_dim:          # len([240,320]) = 2 > 1
    LOGGER.warning(f"updating to 'imgsz={max(imgsz)}'. …")
    imgsz = [max(imgsz)]          # → [320]
```

⇒ **`imgsz` trở thành số nguyên 320.** Cảnh báo này **có thật trong log**:

```
work/logs/q_liteM.log:  WARNING updating to 'imgsz=320'. 'train' and 'val' imgsz must be an integer, …
work/logs/q_liteN.log:  WARNING updating to 'imgsz=320'. …
```

(`q_liteK.log` không có cảnh báo vì nó truyền `IMGSZ=320` ngay từ đầu.)

Sau đó `v8_transforms(dataset, imgsz=320, hyp)` tạo
`RandomPerspective(size=(320, 320), …)` (`data/augment.py:2875–2883`), và
`apply_image` gọi:

```python
cv2.warpAffine(img, M[:2], dsize=(320, 320), borderValue=(114,114,114,114))
```

⇒ **Canvas train luôn vuông 320×320.** Với ảnh gốc 320×240, affine đặt tâm ảnh vào
~(160,160) ⇒ nội dung chiếm khoảng hàng 40…280, tức **~40 hàng xám 114 ở trên và
dưới**, dao động theo `scale ∈ [0.3, 1.7]` và `translate ±15%`.

`args.yaml` vẫn ghi `imgsz: [240, 320]` vì nó được lưu **trước** bước hiệu chỉnh —
đây là lý do đọc `args.yaml` một mình sẽ bị đánh lừa.

### 5.3. Predict: `rect=True` bị ép, nên letterbox là "minimum rectangle"

`engine/model.py:543`:
```python
custom = {"conf": 0.25, "batch": 1, "save": is_cli, "mode": "predict", "rect": True, "embed": None}
args = {**self.overrides, **custom, **kwargs}
```

`engine/predictor.py:233–241`:
```python
same_shapes = len({x.shape for x in im}) == 1
letterbox = LetterBox(self.imgsz,
    auto = same_shapes and self.args.rect and not self.scale_fill and (self.model.format == "pt"),
    stride = self.model.stride)     # = 32
```

4.000 ảnh test đều 320×240, batch 8 ⇒ `same_shapes=True`, `rect=True`, `scale_fill=False`,
format `pt` ⇒ **`auto=True`**.

`data/augment.py:1801–1803` (nhánh `auto`):
```python
r = min(new_shape[0]/shape[0], new_shape[1]/shape[1])
new_unpad = (round(shape[1]*r), round(shape[0]*r))
dw, dh = new_shape[1]-new_unpad[0], new_shape[0]-new_unpad[1]
if self.auto:
    dw, dh = np.mod(dw, self.stride), np.mod(dh, self.stride)   # ← tối thiểu hoá padding
```

Áp dụng cho ảnh 320×240 (h=240, w=320), stride 32:

| Đường | `imgsz` đầu vào | sau `check_imgsz` | r | new_unpad | dh | dh mod 32 | **Tensor thực** | Pad |
|---|---|---|---|---|---|---|---|---|
| Dựng submission (`09_build_sub_final.py:42`) | `320` | `[320,320]` | 1.0 | (320,240) | 80 | **16** | **256×320** | 8 trên + 8 dưới |
| `eval_many --imgsz 240x320` | `[240,320]` | `[256,320]` | 1.0 | (320,240) | 16 | **16** | **256×320** | 8 trên + 8 dưới |
| trainer-val (`dataset.py:344`, `scaleup=False`) | `320` | `[320,320]` | 1.0 | (320,240) | 80 | **16** | **256×320** | 8 trên + 8 dưới |

Cảnh báo trong `work/logs/eval_liteN.txt` xác nhận cột thứ hai:
```
WARNING imgsz=[240, 320] must be multiple of max stride 32, updating to [256, 320]
```

Và `export/out/export_meta.json` xác nhận độc lập cùng kết quả:
```json
"input": { "shape": [1,240,320,3], "layout": "NHWC", "pad_rows": 8, "pad_value": 114 }
```

### 5.4. Kết luận về resolution

**Ba đường suy luận (val, eval_many, dựng submission) cho tensor GIỐNG HỆT nhau:
256×320 với 8+8 hàng xám.** Chúng nhất quán với nhau — đây là điểm tốt.

**Nhưng train thì khác: 320×320 với ~40+40 hàng xám.**

| | Canvas | Hàng xám mỗi phía | Tỉ lệ scale vật thể |
|---|---|---|---|
| Train (liteK, liteM, liteN) | 320×320 | ~40 (dao động theo aug) | 1.0 |
| Suy luận (mọi đường) | 256×320 | 8 | 1.0 |

Vật thể có **cùng kích thước pixel** ở cả hai chế độ (r = 1.0), nhưng **vị trí tương
đối so với biên tensor lệch ~32 hàng** = 8 ô lưới P2. Model phải học trong một phân bố
padding và suy luận trong phân bố khác.

Hệ quả:
1. Tuyên bố của session *"đổi train sang đúng 240×320 giúp mAP50-95 +0,0024"* là **sai** —
   không có thay đổi resolution nào xảy ra.
2. Tuyên bố *"model ăn trực tiếp ảnh gốc 320×240, thoả ràng buộc chặt nhất có thể"*
   (từ thời v10) cũng **không đúng cho nhánh liteB**: tensor luôn cao 256, không phải 240.
3. Ràng buộc đề *"Input image: Tối đa 320×240"* nói về **ảnh đầu vào camera**, và
   ảnh test đúng 320×240 ⇒ **không vi phạm**. Nhưng tensor model cao 256 > 240,
   nên nếu ban tổ chức diễn giải ràng buộc là kích thước tensor thì cần làm rõ.
   Bộ export đã xử lý đúng: graph nhận `[1,240,320,3]` và tự pad 8 hàng bên trong.

---

## 6. Nhánh INTENT — dữ liệu và mô hình

Nguồn: `solution/INTENT.md`, `analysis/textcnn_intent.py`, `results/textcnn_metrics.json`.

| Hạng mục | Giá trị |
|---|---|
| Train | 6.000 câu, cân bằng 1.200/lớp |
| Test | 4.000 câu |
| Nhãn | COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE |
| Model đã dùng | **TextCNN** (`models/textcnn_intent.pt`, 172.809 byte) |
| Params | **41.429** |
| Vocab | 263 token |
| `val_acc` | **1.0** |
| Kiến trúc | Embedding 48 → Conv1D k=2,3,4 (64 filter mỗi cỡ) → global max pool → concat → dense → softmax |
| MAX_LEN | 32 token |

Tiền xử lý `norm()` (`analysis/textcnn_intent.py:26`):
1. lowercase; 2. NFD rồi bỏ dấu kết hợp, `đ → d`; 3. ký tự không phải chữ/số → space, gộp khoảng trắng.
Không stemming, không stopword.

Phương án thay thế đã khảo sát: TF-IDF (word 1–2 + char_wb 2–5, `min_df=2`,
`sublinear_tf=True`) + LogisticRegression C=20 → **0,9998** 5-fold CV.
TextCNN được chọn vì **export được TFLite/ONNX cho ESP32-S3** (đúng kiến trúc slide đề),
dù accuracy thấp hơn một chút.

Đầu ra đóng băng: `results/intent_test_predictions.csv` (4.000 dòng, sinh 09/11 21:46,
**không thay đổi từ đó đến v19**). Phân bố: LOCATION 802, LIST 800, EXIST 800,
COUNT 800, OUT_OF_SCOPE 798 — **giống hệt nhau ở v15, v18, v19**.

> **Điểm cần lưu ý:** `val_acc = 1.0` trên tập val intent **không bảo đảm** accuracy
> test = 1.0. Giả định "LB = 70·mAP50 + 30" chỉ đúng nếu intent test đạt tuyệt đối.
> Sai số 1 câu = 1/4000 = 0,00025 accuracy = **0,0075 điểm LB**. Nếu intent test
> đạt 0,999 thì mất 0,03 điểm — nhỏ nhưng không bằng 0. Toàn bộ bất định của ước
> lượng LB vì thế nằm ở nhánh detection.

---

## 7. Tóm tắt các phép kiểm chứng chỉ đọc đã thực hiện

| Phép kiểm tra | Kết quả |
|---|---|
| Đếm ảnh các split `ds_local`, `ds_all` | train 5.680 / vc 320 / mon 92 / val 0; ds_all train 6.000 / mon 92 |
| `mon ∩ train` (cả hai dataset) | **92/92** |
| `train ∩ vc` (ds_local) | 0 |
| `ds_all train == ds_local train ∪ vc` | True |
| `val_clean.txt` vs `ds_local/images/vc` | trùng khớp 320/320 |
| `clean_val ∩ ds_all train` | **320/320** |
| Header PNG 4.000 ảnh test | 100% ở 320×240 |
| Cảnh báo `imgsz` trong log liteM/liteN | `updating to 'imgsz=320'` |
| `export_meta.json` pad | `pad_rows: 8, pad_value: 114` |