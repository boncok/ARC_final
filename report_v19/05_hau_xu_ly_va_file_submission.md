# 05 — Hậu xử lý và cấu trúc file `submission_kd_v19.csv`

---

## 1. Sơ đồ pipeline dựng file

```
work/runs/q_liteN/weights/last.pt
        │
        │  work/build_sub.py            (shim 10 dòng: sys.path + import lite_head + runpy)
        ▼
solution/scripts/09_build_sub_final.py
        │
        ├─► predict_test()  ── detlib.predict_dir(weights, data/test/images,
        │                        imgsz=320, conf=0.0005, iou=0.9, tta=False, max_det=300)
        │                        batch=8, device=xpu:0, stream=True
        │                        → 179.494 detection thô / 4.000 ảnh
        │                        → cache work/predcache_v19.npz  (6.751.383 byte)
        │
        ├─► apply_global()  ── NMS per-class IoU 0.65 → clip biên → lọc box >1px
        │                        → gộp → top-100 theo score toàn cục
        │                        → 91.163 box (22,79/ảnh)
        │
        ├─► results/intent_test_predictions.csv  ── 4.000 nhãn intent (đóng băng từ 09/11)
        │
        └─► data/sample_submission.csv  ── khung thứ tự 8.000 dòng
                ▼
        submission_kd_v19.csv   (6.741.366 byte)
```

### Vì sao cần shim `work/build_sub.py`

`torch.load(..., weights_only=False)` unpickle object `DetectionModel` có head là
`lite_head.DetectLite`. Muốn unpickle được, module `lite_head` phải import được.
Shim chèn `work/` và `work/pysandbox/` vào `sys.path`, `import lite_head`, rồi
`runpy.run_path("solution/scripts/09_build_sub_final.py", run_name="__main__")`
với nguyên `sys.argv`. Nhờ vậy script gốc **không bị sửa một dòng nào**.

Đây là một quyết định thiết kế tốt: giữ script dựng submission "sạch" theo đúng
cấu hình đã kiểm định, và cô lập phần môi trường vào một shim riêng.

---

## 2. Hằng số hậu xử lý (`09_build_sub_final.py:30–33`)

```python
W, H = 320, 240
CONF    = 0.0005
IOU     = 0.65
MAX_DET = 100
```

**Không có tham số dòng lệnh cho conf/iou/max_det** trong script này — chúng hardcoded.
Muốn đổi phải sửa file (điều mà báo cáo này không làm). Đây là khác biệt chính so với
`analysis/build_sub_global.py` (dùng cho v16/v17) vốn có `--conf` và `--iou`.

---

## 3. Tầng 1 — suy luận thô (`detlib.predict_dir`, `solution/lib/detlib.py:16`)

```python
model = YOLO(str(w))
for r in model.predict(source=…, imgsz=imgsz, conf=conf, iou=iou,
                       max_det=max_det, augment=tta, device=device,
                       stream=True, verbose=False, batch=batch, save=False):
```

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `imgsz` | 320 | → letterbox **256×320** (xem [04 mục 5](04_du_lieu_va_giao_thuc_do.md)) |
| `conf` | **0.0005** | giữ cả box rất yếu — cần cho mAP |
| `iou` | **0.9** | NMS của ultralytics, **rất lỏng** — cố tình giữ nhiều box trùng |
| `max_det` | **300** | trần rộng để tầng 2 còn chỗ lọc |
| `augment` | **False** | **không TTA** — đúng ràng buộc đề |
| `batch` | 8 | |
| `save` | False | không ghi ảnh ra đĩa |

Toạ độ trả về là **xyxy tuyệt đối trong hệ ảnh gốc 320×240** (ultralytics tự scale ngược
qua `r.boxes.xyxy`), kiểu `float64`. Nên bước clip sau này là để chữa sai số làm tròn
chứ không phải để đổi hệ toạ độ.

Cache `predcache_v19.npz` lưu theo khoá `f"{name}|b"`, `|s`, `|c` + mảng `names`.
**Nếu cache tồn tại, script đọc cache và bỏ qua hoàn toàn bước suy luận** — nghĩa là
đổi `--weights` mà quên đổi `--cache` sẽ **âm thầm dựng lại submission từ model cũ**.
Đây là một cái bẫy vận hành đáng kể (xem R7).

---

## 4. Tầng 2 — `apply_global()` (dòng 52–79)

Với mỗi ảnh, lặp qua **7 lớp riêng biệt**:

```python
for c in range(7):
    m = (d["cls"] == c) & (d["scores"] >= conf)     # conf = 0.0005
    r = detlib.nms(boxes[m], scores[m], full(c), iou_thr=0.65)
    bb[:, [0,2]] = bb[:, [0,2]].clip(0, 320)        # kẹp x
    bb[:, [1,3]] = bb[:, [1,3]].clip(0, 240)        # kẹp y
    ok = (bb[:,2]-bb[:,0] > 1) & (bb[:,3]-bb[:,1] > 1)   # bỏ box ≤1px
```

rồi gộp tất cả lớp và **cắt top-100 theo score toàn cục**:

```python
if len(ss) > max_det:
    o = np.argsort(-ss)[:max_det]
```

### Bốn đặc tính cần hiểu rõ

1. **NMS là class-aware** (`detlib.nms`, `detlib.py:126`, lặp `for c in np.unique(cls)`).
   Hai box trùng khít nhưng **khác lớp** đều được giữ. Hệ quả đo được: **2.004 cặp
   cross-class có IoU ≥ 0.9** trong v19 (xem mục 7).
2. **NMS hai tầng**: ultralytics đã NMS ở IoU 0.9, rồi code này NMS lại ở 0.65.
   Tầng 1 lỏng để không mất box thật; tầng 2 chặt để giảm FP. Thiết kế hợp lý.
3. **Lọc conf ở tầng 2 là thừa**: tầng 1 đã lọc `conf=0.0005`, tầng 2 lọc lại đúng
   `>= 0.0005`. Không có box nào bị loại thêm. (Khác với v16/v17: tầng 1 conf 0.0001,
   tầng 2 cũng 0.0001 — cũng thừa.)
4. **Top-100 toàn cục, không phải per-class**. Đây là lựa chọn đã được kiểm định:
   comment trong `analysis/build_sub_global.py` ghi *"per-class KHÔNG hơn global
   (Δ = −0.0005) ⇒ dùng global cho an toàn, tránh overfit 320 ảnh"*.
   Thực đo: chỉ **6/4.000 ảnh** chạm trần 100 ⇒ trần này gần như không ràng buộc.

### NMS tự cài (`detlib.nms`)

Greedy theo score giảm dần, `used |= ov >= iou_thr`, cài bằng numpy thuần với
`iou_matrix` broadcast. Chạy CPU. Với ≤300 box/ảnh thì đủ nhanh; đây là lựa chọn
đúng vì NMS trên XPU rất chậm (xem `xpu_patch`).

Lưu ý: `used[i] = True` được gán lại sau vòng `used |= …` để bảo đảm box đang xét
không tự loại chính nó — xử lý đúng một lỗi kinh điển của greedy NMS.

---

## 5. Ghi CSV (dòng 100–118)

```python
sample = list(csv.DictReader(open(DATA / "sample_submission.csv")))
wr.writerow(["task_type", "sample_id", "prediction"])
for row in sample:                       # ← đi theo THỨ TỰ của sample_submission
    if row["task_type"] == "DETECTION":
        d = post.get(sid + ".png") or post.get(sid)
        payload = [{"class_id": int(c), "score": round(float(s), 5),
                    "bbox": [round(float(b[0]),2), …]} for b,s,c in zip(…)]
        wr.writerow(["DETECTION", sid, json.dumps(payload, separators=(",",":"))])
    else:
        wr.writerow(["INTENT", sid, intent[sid]])
```

| Đặc điểm | Giá trị |
|---|---|
| Header | `task_type,sample_id,prediction` |
| Thứ tự dòng | **theo `data/sample_submission.csv`**, không sort lại |
| Số dòng | 8.000 (4.000 DETECTION + 4.000 INTENT) |
| Định dạng prediction (DET) | JSON array, `separators=(",",":")` — không space |
| Làm tròn score | 5 chữ số thập phân |
| Làm tròn bbox | 2 chữ số thập phân, xyxy absolute, hệ 320×240 |
| Ảnh không có box | `[]` (thực tế: **0 ảnh**) |
| Định dạng prediction (INTENT) | chuỗi nhãn thô, ví dụ `LIST` |
| Encoding | UTF-8, `newline=""` |

Việc bám thứ tự `sample_submission.csv` và tra intent theo `question_id` là **đúng
và an toàn** — không giả định thứ tự song song giữa hai nhiệm vụ.

`DATA` lấy từ env `LAN2_DATA` hoặc mặc định `PKG/"data"` (dòng 26). Trong lần chạy
v19 không set `LAN2_DATA` ⇒ dùng `FINAL_VONG_LOAI/data`.

---

## 6. Số liệu kiểm chứng độc lập: v18 vs v19

Đếm lại bằng script stdlib + numpy **chỉ đọc**, không dùng `check_v18.py`:

| Chỉ số | v18 (`q_liteK/best`) | **v19 (`q_liteN/last`)** | Δ |
|---|---|---|---|
| Số dòng | 8.000 | 8.000 | 0 |
| DETECTION / INTENT | 4.000 / 4.000 | 4.000 / 4.000 | 0 |
| Tổng box | 89.298 | **91.163** | +1.865 |
| Box/ảnh trung bình | 22,32 | **22,79** | +0,47 |
| Box score ≥ 0,5 | 25.196 | **25.172** | **−24** |
| Box ngoài biên | 0 | 0 | 0 |
| Ảnh rỗng | 0 | 0 | 0 |
| Max box/ảnh | 100 | 100 | — |
| Ảnh chạm trần 100 | 4 | **6** | +2 |
| Score min / trung vị / p90 / max | 0.0005 / 0.00481 / 0.90798 / 0.98128 | 0.0005 / **0.00432** / 0.90558 / **0.97270** | |
| Box w≤2 hoặc h≤2 | 23 | **134** | +111 |
| Diện tích box trung vị (px²) | 695,1 | **723,1** | +28 |
| Diện tích max (px²) | 62.859,5 | **26.513,4** | −36.346 |
| Box diện tích < 64 px² | 497 | **405** | −92 |
| Box diện tích < 256 px² | 13.154 | **12.487** | −667 |
| Cặp cross-class IoU ≥ 0.9 | 2.231 | **2.004** | −227 |

**Phân bố score:**

| Dải score | v18 | v19 |
|---|---|---|
| < 0,01 | 50.880 (57,0%) | **53.242 (58,4%)** |
| 0,01 – 0,1 | 9.771 | 9.493 |
| 0,1 – 0,5 | 3.451 | 3.256 |
| ≥ 0,5 | 25.196 | 25.172 |

**Phân bố lớp:**

| class_id | lớp | v18 | v19 | Δ |
|---|---|---|---|---|
| 0 | bottle | 12.039 | 10.863 | −1.176 |
| 1 | cup | 13.463 | 15.119 | +1.656 |
| 2 | phone | 12.476 | 13.746 | +1.270 |
| 3 | book | 10.233 | 11.095 | +862 |
| 4 | mouse | 15.512 | 14.665 | −847 |
| 5 | box | 7.354 | 7.291 | −63 |
| 6 | toy_car | 18.221 | 18.384 | +163 |

**Phân bố intent (giống hệt nhau ở v15/v18/v19):**
LOCATION 802 · LIST 800 · EXIST 800 · COUNT 800 · OUT_OF_SCOPE 798.

### Diễn giải

- **Số box score ≥ 0,5 gần như không đổi** (25.196 → 25.172, −24) trong khi tổng box
  tăng 1.865. Nghĩa là phần tăng thêm **nằm hoàn toàn ở dải score thấp** — đó là
  "đuôi mAP", không phải phát hiện mới tự tin. Phù hợp với việc chất lượng thật
  của liteN ≈ liteM (xem [04 mục 3](04_du_lieu_va_giao_thuc_do.md)).
- v19 **bớt box khổng lồ** (max area 62.859 → 26.513) và bớt box siêu nhỏ (<64 px²:
  497 → 405) ⇒ phân bố kích thước box **gọn hơn**, thường là dấu hiệu tốt.
- Nhưng v19 **nhiều box 1–2 px hơn hẳn** (23 → 134). Bộ lọc `> 1` để lọt chúng.
  Đây gần như chắc chắn là FP; nâng ngưỡng lên `> 2` hoặc `> 3` là một tinh chỉnh
  rẻ tiền đáng thử (R5).
- Dịch chuyển phân bố lớp (bottle −1.176, cup +1.656, phone +1.270) cho thấy
  **ranh giới quyết định giữa các lớp thay đổi đáng kể** giữa liteK và liteN,
  dù tổng số box tin cậy không đổi. Đây là dấu hiệu head cls chưa ổn định.

---

## 7. Chẩn đoán: trùng lặp chéo lớp

Vì NMS là class-aware, hai box gần trùng khít khác lớp cùng tồn tại. Đếm theo
**ngưỡng score của box thấp hơn** trong cặp (v19, IoU ≥ 0.9):

| Score thấp hơn ≥ | Số cặp |
|---|---|
| 0.0 (tất cả) | **2.004** |
| 0.01 | 1.016 |
| 0.1 | 596 |
| **0.5** | **113** (trên **108 ảnh**) |

Ví dụ thật (trích từ v19):

```
img_0011  class 2 (phone)   score 0.52526  bbox [145.80, 33.97, 174.94, 50.54]
          class 6 (toy_car) score 0.51160  bbox [145.03, 34.14, 174.55, 50.33]

img_0039  class 4 (mouse)   score 0.73478  bbox [178.31,125.67,196.98,149.85]
          class 6 (toy_car) score 0.60841  bbox [178.25,125.56,196.74,149.66]

img_0168  class 4 (mouse)   score 0.84397  bbox [ 55.52,145.44, 84.21,167.48]
          class 6 (toy_car) score 0.73932  bbox [ 55.76,145.52, 84.42,167.44]
```

**113 cặp mà cả hai box đều ≥ 0,5** nghĩa là 113 FP điểm cao chắc chắn (một vật
không thể vừa là phone vừa là toy_car). Chúng nằm ở **đầu** bảng xếp hạng score
nên ảnh hưởng precision trực tiếp, không bị pha loãng như đuôi score thấp.

Các cặp nhầm chủ yếu: **phone ↔ toy_car**, **mouse ↔ toy_car** — vật nhỏ, hình dáng
gần nhau. Điều này **ủng hộ giả thuyết nút thắt nằm ở head phân loại** (cls 40 kênh),
và là lý do chính đáng để thử lại liteO với cls 47.

Một lượt NMS class-agnostic ở IoU ~0.9 (hoặc "mỗi cụm box trùng chỉ giữ lớp argmax")
sẽ loại tối đa 113 FP điểm cao. **Chưa rõ có tăng mAP hay không** vì không có nhãn
test — phải thử trên clean-val held-out của liteM (R5).

---

## 8. Khác biệt hậu xử lý giữa v17 và v18/v19 — phép so sánh bị nhiễu

| Submission | Script dựng | conf | raw dets | post dets |
|---|---|---|---|---|
| v16 | `analysis/build_sub_global.py` | **0.0001** | 436.656 | 213.621 |
| v17 | `analysis/build_sub_global.py` | **0.0001** | 433.502 | 209.341 |
| v18 | `work/build_sub.py` → `09_build_sub_final.py` | **0.0005** | 172.535 | 89.298 |
| **v19** | `work/build_sub.py` → `09_build_sub_final.py` | **0.0005** | **179.494** | **91.163** |

Nguồn: `work/logs/build_v16.log`, `build_v17.log`, `build_v18.log`, `build_v19.log`.

⇒ **v17 → v18 thay đổi ĐỒNG THỜI model (soup_v18 → liteK) và ngưỡng conf
(0.0001 → 0.0005), giảm số box 2,34 lần.** Mọi suy luận "model mới tốt hơn nên
LB tăng" từ cặp v17/v18 đều **bị nhiễu bởi thay đổi hậu xử lý**.

Ngưỡng conf thấp hơn thường **có lợi cho mAP** (thêm TP ở recall cao). Việc nâng
conf từ 0.0001 lên 0.0005 có thể đã **làm giảm** mAP một chút, che lấp phần tăng
thật của model. Đây là một biến chưa được kiểm soát trong toàn bộ chuỗi thí nghiệm.

Ngoài ra `09_build_sub_final.py` và `build_sub_global.py` **khác nhau về đường dẫn**:
script mới đọc `FINAL_VONG_LOAI/data/test/images` và
`FINAL_VONG_LOAI/results/intent_test_predictions.csv`; script cũ đọc
`egde-ai-challenge-2026-lan-2-qualifiers/test/images` và
`QUALIFIER_SOLUTION/results/intent_test_predictions.csv`.

**Đã kiểm chứng — hai nguồn là MỘT:**
- 4.000 tên file trùng khớp, và **cả 4.000 ảnh giống nhau từng byte** (so MD5).
- Hai file `intent_test_predictions.csv` **MD5 trùng nhau**.

⇒ Không có rủi ro chấm nhầm tập test. Khác biệt duy nhất giữa v17 và v18/v19 là
**model + ngưỡng conf**, đúng như bảng trên.

---

## 9. Điểm yếu của trình kiểm tra hợp lệ

`work/check_v18.py` (đã bị `sed -i` sửa tại chỗ để trỏ sang v19):

| Điểm yếu | Chi tiết |
|---|---|
| Dung sai biên quá rộng | Dòng 16 dùng `320.01 / 240.01` ⇒ box tràn ≤0,01 px **không bị phát hiện** |
| Không kiểm tra thứ tự | Không đối chiếu `sample_id` với `sample_submission.csv` (script build có làm, nhưng validator thì không) |
| Không kiểm tra trùng `sample_id` | Một dòng lặp lại sẽ không bị bắt |
| Không kiểm tra score ∈ [0,1] | |
| Không kiểm tra nhãn intent hợp lệ | Nhãn lạ vẫn lọt |
| Không kiểm tra `class_id ∈ [0,6]` | |
| Tên file gây hiểu lầm | `check_v18.py` nhưng đang kiểm tra v19 — bị sửa bằng `sed`, mất dấu vết |

Với v19 tất cả các chỉ số đều đạt nên không có hậu quả thực tế. Nhưng nếu tái sử dụng
pipeline này, nên viết một validator chặt hơn (R7).