# 06 — Phân tích phản biện

Tài liệu này tách bạch **ba loại**: (A) những gì vững và đã kiểm chứng,
(B) những nhận định sai hoặc chưa được chứng minh trong session,
(C) rủi ro hợp lệ và rủi ro phương pháp luận.

Mọi mục đều kèm bằng chứng đọc được trên đĩa.

---

## A. Những gì vững

### A1. Kiến trúc rebalance là đóng góp thật và lớn nhất

| Bước | Thay đổi | Δ mAP50 (clean-val, held-out) |
|---|---|---|
| Model cũ → liteA | head 148.397 → 54.957; backbone 8/16/16 → 16/32/40/48 | **+0,0156** (0,9604 → 0,9760) |
| liteA → liteB | head 54.957 → 23.341 (DW); body 143.956 → 173.408 | +0,0039 (0,9760 → 0,9799 qua liteE/F) |

Cả hai đều đo trên **clean-val held-out thật** (ds_local train không chứa vc).
Đây là bằng chứng đáng tin, và là insight giá trị nhất của toàn bộ dự án:
**với ngân sách 200k, đặt dung lượng vào body quan trọng hơn head**.

### A2. Chốt chặn hợp lệ bằng `assert`

`work/lite_trainer.py:47` `assert p <= 200_000` đã **chặn đứng 2 lần chạy sai**
(liteJ: 230.565 và 200.157) trước khi tốn GPU. Đây là thực hành tốt: kiểm tra ràng
buộc cứng ngay tại điểm dựng model, không phải sau khi train.

### A3. Giao thức A/B halves

Chia 320 ảnh val thành 2 nửa xen kẽ và yêu cầu cải thiện **cùng dấu trên cả hai**
là một biện pháp chống overfit vào tập val nhỏ, đúng bài bản. Đã được dùng thật
khi đánh giá soup.

### A4. Kỷ luật "một training một lúc"

Sau khi `q_liteB` + `q_liteC` chạy song song cùng chết ở epoch 3 vì
`numpy._core._exceptions._ArrayMemoryError` (mỗi process `cache="ram"` toàn dataset),
nhóm chuyển sang chạy tuần tự. Mọi run sau đó đều hoàn tất. Bài học được ghi lại
và áp dụng nhất quán.

### A5. Nhất quán giữa các đường suy luận

Val của trainer, `eval_many`, `build_sub`, và graph TFLite export **đều cho tensor
256×320 với 8+8 hàng xám 114**. Xác nhận độc lập qua `export_meta.json`
(`pad_rows: 8, pad_value: 114`). Không có lệch pha giữa lúc đo và lúc nộp.

### A6. Không TTA, không ensemble

`detlib.predict_dir(..., tta=False)` và chỉ một file weight. Model soup (nếu dùng)
là **trung bình trọng số** các checkpoint cùng kiến trúc → vẫn một model, một lần
suy luận, hợp lệ. v19 thậm chí không dùng soup.

### A7. Pipeline export giải được bài toán lượng tử hoá

| Biến thể | Kích thước | mAP50 (120 val) | Δ vs FP32 | ms/ảnh x86 |
|---|---|---|---|---|
| FP32 torch | — | 0,97280 | ref | 49,7 |
| INT8 PTQ thuần | 449.992 B | 0,72245 | **−0,2496** ❌ | 18,0 |
| INT8 QAT | 452.352 B | 0,79193 | −0,1809 ❌ | 17,2 |
| **INT16 act + INT8 weight, QAT** | **530.032 B** | **0,97103** | **−0,0018** ✅ | 121,7 |

Chẩn đoán đúng nguyên nhân INT8 thuần sụp đổ: **per-tensor activation range của
CONV đầu vào**. Chuyển sang int16 activation + QAT distillation giữ được gần như
toàn bộ chất lượng. Decode C verify **khớp tuyệt đối** với Python
(`verify_firmware_int16.json`: delta −7,3e-07 ở chế độ eval_parity).
18 op đều có trong esp-tflite-micro.

---

## B. Nhận định sai hoặc chưa được chứng minh

### B1. ❌ "Train ở đúng 240×320 native" — SAI (F1)

**Session nói gì:** *"Đổi train sang đúng 240×320 … giúp mAP50-95 +0,0024 và
mAP50 +0,0004 → hướng đúng"* (dòng 23832), và mô tả liteM/liteN là "240×320 native".

**Thực tế:** `work/logs/q_liteM.log` và `q_liteN.log` đều chứa:
```
WARNING updating to 'imgsz=320'. 'train' and 'val' imgsz must be an integer, …
```

**Nguyên nhân gốc:** `engine/trainer.py:361` gọi
`check_imgsz(imgsz, stride=gs, floor=gs, max_dim=1)`. Với `max_dim=1`, mọi list
`[h,w]` bị rút về `max(h,w)`. Ultralytics **không hỗ trợ ảnh chữ nhật khi train**
(trừ `rect=True`, vốn tắt mosaic/mixup).

**Hệ quả:** liteK, liteM, liteN **train cùng một resolution 320×320**. Khác biệt
thật sự giữa liteK và liteM chỉ là: +160 epoch, lr 0,006→0,005, seed 777→4242,
init từ liteK/best. Mức tăng +0,0004 mAP50 **không cùng dấu trên A/B**
(A −0,0018, B +0,0025) ⇒ theo chính tiêu chí của nhóm, **đây là nhiễu**.

**Mức độ nghiêm trọng:** cao. Nó khiến nhóm tin rằng đã mở khoá một lever
("native resolution") trong khi lever đó chưa hề được chạm tới, và ngừng tìm
kiếm hướng khác.

### B2. ❌ "mon 92 ảnh hoàn toàn held-out, chưa từng train" — SAI (F2)

**Session nói gì:** *"em kiểm tra bằng split mon 92 ảnh hoàn toàn held-out:
liteN = liteM = 0,9888 ⇒ phần lớn 'tăng' trên clean-val là do đã thấy ảnh,
không phải tổng quát hoá"* (dòng 24067).

**Thực tế:** đếm trực tiếp → `mon ∩ train = 92/92` trong **cả** `ds_local` và `ds_all`.
Chính `work/make_ds_all.py` và block tóm tắt session dòng 21536 đã ghi
*"val bị leak vì mon ⊂ train"*.

**Nguyên nhân gốc:** mon được tạo ra như một tập **monitor trong train** (để theo
dõi loss trên ảnh quen), không phải holdout. Khi `ds_all` ra đời, `val` được trỏ
vào mon vì không còn tập nào khác — và người viết biết rõ điều đó. Tin nhắn tổng
kết cuối cùng đã **quên** ràng buộc này và mô tả ngược lại.

**Hệ quả:** phép "kiểm chứng độc lập" duy nhất được dùng để kết luận về liteN
**không độc lập**. Kết luận cuối (clean-val của liteN là lạc quan) vẫn đúng,
nhưng lý do đúng phải là: **320/320 ảnh clean-val nằm trong train của liteN**,
chứ không phải vì mon.

### B3. ⚠️ So sánh liteN 0,9851 với liteK 0,9825 là không hợp lệ (F3)

| Model | Tập train | clean-val có held-out? | mAP50 |
|---|---|---|---|
| liteK | ds_local (5.680, không chứa vc) | ✅ | 0,9825 |
| liteM | ds_local | ✅ | 0,9829 |
| **liteN** | **ds_all (6.000, chứa cả vc)** | ❌ | **0,9851** |

**Không thể trừ hai số này.** +0,0026 bao gồm cả phần memorization 320 ảnh
đã train 240 epoch.

Ước lượng trung thực (giả định gap memorization của liteN ≈ liteM = 0,0059):
liteN held-out ≈ 0,9888 − 0,0059 = **0,9829**, tức **bằng liteM**.
Giả định này yếu (hai tập ảnh khác độ khó) nhưng cho thấy **không có bằng chứng
liteN tốt hơn liteM**.

**Hệ quả:** v19 nên được coi là **bản nộp thăm dò** để chốt hệ số val→LB,
không phải một bước tiến đã chứng minh. Kỳ vọng 98,45–98,6 của session là
hợp lý, nhưng nên hạ xuống khoảng 98,35–98,5.

### B4. ⚠️ "Nút thắt là capacity head, chênh 0,0018" — chưa được chứng minh sạch

Bằng chứng: liteI (head `Detect` 185.845) đạt 0,9843 so với liteK (head lite 23.341)
đạt 0,9825, cùng body.

**Nhiễu chưa loại trừ:**
1. liteI train head đó **200 epoch từ random**; liteK train head lite **160 epoch**.
   Khác số epoch.
2. liteI **không có KD**, liteK cũng không — điểm này giống nhau. ✅
3. liteI khởi từ liteH/last; liteK khởi từ liteI/last (tức **đã train thêm 200 ep**).
   Body của liteK "già" hơn ⇒ có thể bão hoà hơn.
4. Head `Detect` chuẩn có `c2=64, c3=24` — **nhánh box rộng hơn nhiều** nhưng
   nhánh cls **hẹp hơn** (24 so với 40). Vậy khác biệt không thuần túy là
   "head to hơn", mà là **phân bổ box/cls khác nhau**. liteI hơn ở box, kém ở cls.

**Kết luận đúng hơn:** bằng chứng cho thấy *cấu hình head hiện tại chưa tối ưu*,
nhưng **không** chứng minh được rằng cứ tăng cls_ch là tăng mAP. liteO (cls 47)
là một thí nghiệm hợp lý nhưng bị huỷ ở ep18 — **giả thuyết vẫn mở**.

### B5. ⚠️ Số tham số của liteI mâu thuẫn giữa các nguồn

| Nguồn | Giá trị |
|---|---|
| `work/logs/q_liteI.log` (model summary lúc dựng) | **359.253** |
| Phân rã giải tích (173.408 body + 185.845 head) | **359.253** ✅ khớp |
| Session dòng 22033, 22415 (inspect checkpoint) | **364.917** / head 191.509 |

Chênh **5.664**, chưa giải thích được. Cả hai đều vượt trần nên kết luận
"liteI không hợp lệ" vẫn đúng. Nhưng **không nên trích 364.917 như sự thật**.

Nguyên nhân có thể: dòng 49 của `train_lite2.py` lỗi (`r.model` không tồn tại trên
`DetMetrics`) nên PARAMS không được in từ log; session phải đo bằng script inspect
riêng, và script đó có thể đếm cả buffer hoặc một thành phần khác.

### B6. ❌ `erasing=0.15` và `auto_augment=randaugment` là tham số chết

Cả hai chỉ được dùng trong `classify_augmentations()` (`data/augment.py:2978, 3067`),
**không** nằm trong `v8_transforms()` của detection. Mọi run lite đều truyền chúng
vào nhưng **không có tác dụng gì**.

Không gây hại, nhưng: (a) làm nhiễu các so sánh "augmentation khác nhau";
(b) cho thấy việc tinh chỉnh tham số chưa được kiểm chứng bằng cách đọc mã
augmentation thực tế.

### B7. ⚠️ `train_lite2.py` crash sau khi train xong

Cả 4 run liteI/K/M/N đều:
```
TRAIN_DONE F:…
Traceback (most recent call last)
AttributeError: 'DetMetrics' object has no attribute 'model'
```
ở dòng 49. `m.train()` trả về `DetMetrics`, không có `.model`.

**Hậu quả thực tế:** nhẹ — weight và `results.csv` đã lưu đủ, watcher vẫn bắt được
`TRAIN_DONE`. Nhưng nó làm mất dòng in PARAMS/RESULTS, buộc phải đo thủ công
(xem B5), và là một lỗi lẽ ra phải sửa ngay lần đầu.

### B8. ⚠️ v17 → v18 thay đổi đồng thời model VÀ hậu xử lý

conf 0.0001 → 0.0005, số box 209.341 → 89.298 (giảm 2,34 lần). Mọi suy luận
"model tốt hơn ⇒ LB tăng" từ cặp này đều bị nhiễu. Ngưỡng conf thấp thường
**có lợi cho mAP**, nên rất có thể việc nâng conf đã **ăn bớt** phần tăng của model.

Đây là biến chưa được kiểm soát trong toàn bộ chuỗi v15→v19.

### B9. ⚠️ `best.pt` không phải checkpoint tốt nhất theo mAP50

Ultralytics chọn `best.pt` theo `fitness = 0.1·mAP50 + 0.9·mAP50-95`.
Với liteN: `best.pt` = **epoch 216**, còn epoch tốt nhất theo **mAP50** (metric
chấm điểm) là **epoch 102** (0,98232 so với 0,98173 của ep216).

Vì đề chấm **chỉ mAP50**, việc chọn theo fitness là **lệch mục tiêu**. Với liteN
chênh lệch nhỏ (0,0006) và cả hai đều trên val leak nên không quan trọng; nhưng
với các run held-out (liteK, liteM) thì nên chọn theo mAP50 thuần.

### B10. ⚠️ Bẫy tên gọi và bẫy cache

- `work/soups/soup_v19.pt` **không phải** model của `submission_kd_v19.csv`
  (nó là bản sao của soup_v18). Số hiệu soup và submission lệch nhau.
- `09_build_sub_final.py:38` — **nếu cache tồn tại thì bỏ qua suy luận**.
  Đổi `--weights` mà quên đổi `--cache` sẽ âm thầm dựng lại từ model cũ.
  Trong lần chạy v19 cache mới (`predcache_v19.npz`) nên đúng, nhưng đây là
  rủi ro vận hành thường trực.
- `work/check_v18.py` bị `sed -i` sửa tại chỗ để trỏ sang v19 ⇒ tên file nói dối
  nội dung, và mất dấu vết kiểm tra của v18.

---

## C. Rủi ro hợp lệ và rủi ro triển khai

### C1. Đối chiếu ràng buộc đề thi

| Ràng buộc | Yêu cầu | v19 / hiện trạng | Đánh giá |
|---|---|---|---|
| Tham số detection | ≤ 200.000 | **196.749** thô / **194.021** fused | ✅ an toàn mọi cách đếm |
| Input image | ≤ 320×240 | ảnh test **320×240**; tensor model **256×320** | ⚠️ xem dưới |
| Không ensemble / TTA | 1 model, 1 lần suy luận | `tta=False`, 1 weight | ✅ |
| Model INT8 | ≤ 1,5 MB | `model_int16.tflite` **530.032 B** | ⚠️ xem dưới |
| Latency chung kết | ≤ 10 s | **chưa đo trên ESP32-S3** | ❌ chưa chứng minh |
| Pretrained | được dùng, phải khai báo | teacher YOLO11m + weight vòng loại | ⚠️ cần khai báo |

**Về input:** đề nói *"Input image: Tối đa 320×240"* và mô tả camera OV7670 320×240.
Ảnh đầu vào đúng 320×240 ⇒ **không vi phạm**. Tensor 256×320 là kết quả letterbox
nội bộ, và graph export nhận `[1,240,320,3]` rồi tự pad 8 hàng. Tuy nhiên nếu ban
tổ chức diễn giải ràng buộc là **kích thước tensor input của model**, thì 256 > 240
là vi phạm. **Cần hỏi rõ.** Cách phòng thủ: dựng bản export/graph nhận đúng
240×320 không pad (model có stride detect 16 nên 240 chia hết 16 — khả thi về
mặt kiến trúc, chỉ cần bỏ lớp ép sàn stride 32).

**Về INT8:** đề ghi *"Quantization (Model INT8): Tối đa 1,5 MB"*. Bản tốt nhất
hiện tại là **int16 activation + int8 weight**. Weight đúng int8, kích thước
0,53 MB < 1,5 MB. Nhưng **activation int16** có thoả chữ "Model INT8" không?
INT8 thuần thì đạt yêu cầu chữ nghĩa nhưng **mAP50 sụp còn 0,72–0,79**
(mất 13–18 điểm LB). Đây là **đánh đổi sống còn giữa hợp lệ và điểm**, cần
ban tổ chức xác nhận. Nếu bắt buộc INT8 thuần, phải đầu tư QAT tốt hơn
(per-channel activation, hoặc giữ lớp đầu vào ở int16 riêng).

**Về latency:** int16 mất **121,7 ms/ảnh trên x86 CPU** (kernel reference,
không SIMD/esp-nn). ESP32-S3 @240 MHz chậm hơn x86 rất nhiều; **chưa có phép đo
nào trên board**. Ràng buộc ≤10 s cho cả pipeline (det + intent + logic) là
rủi ro lớn nhất của vòng chung kết. `export/README_EXPORT.md:344` tự thừa nhận:
*"Tốc độ int16 trên ESP32-S3 chưa đo … cần benchmark trên board."*

### C2. Bộ export không khớp model của v19 (F5)

`export/out/export_meta.json`:
```json
"weights": "F:\\…\\FINAL_VONG_LOAI\\work\\soups\\soup_v18.pt"
```

Tức `det_model.cc`, `model_config.h`, `model_int16.tflite` đều sinh từ **soup_v18**
(model của v17/v18), **không phải `q_liteN/last.pt`** (model của v19).

Session đã ghi nhận việc này và đề xuất chạy lại `export/run_export.sh` khi chốt
weight, nhưng **chưa chạy**. Nếu nộp bài chung kết với bộ export hiện tại thì
model trên board **khác** model đã chấm LB.

### C3. Arena PSRAM

| Biến thể | Arena ước lượng | `DET_ARENA_KB` |
|---|---|---|
| int16 | peak 2.949.120 B + metadata 103.040 B + 10% = 3.357.376 B | **3584** |
| int8 | peak 1.474.560 B + metadata 98.448 B + 10% = 1.730.308 B | 2048 |

ESP32-S3 N16R8 có 8 MB PSRAM ⇒ 3,5 MB thoải mái. Nhưng board 8 MB flash / 2 MB
PSRAM sẽ không đủ. Arena là **ước lượng phân tích**, không phải
`arena_used_bytes()` thật của TFLM — sai số vài % là bình thường, cần xác nhận
bằng log `AllocateTensors` lần build đầu.

### C4. Rủi ro phương pháp luận tổng thể

Chuỗi thí nghiệm v15 → v19 **thay đổi nhiều biến cùng lúc** ở mỗi bước:

| Cặp | Biến thay đổi đồng thời |
|---|---|
| v15 → v16 | kiến trúc (liteA → liteB) + KD + soup + conf |
| v16 → v17 | soup khác + số epoch |
| v17 → v18 | model (soup_v18 → liteK) + **conf 0.0001 → 0.0005** + script dựng |
| v18 → v19 | model (liteK → liteM → liteN) + **tập train 5.680 → 6.000** + epoch + lr + seed |

Không có cặp nào là **đối chứng sạch**. Vì vậy:
- Không quy được ΔLB cho một nguyên nhân cụ thể.
- Không biết lever nào còn dư địa.
- Offset val→test dao động 0,0043–0,0084 mà không giải thích được.

**Đây là vấn đề phương pháp luận lớn nhất của dự án**, lớn hơn cả các lỗi kỹ thuật.
Khắc phục rẻ nhất: cố định hậu xử lý, cố định tập val held-out, và mỗi lần chỉ đổi
một biến (xem R1, R3).

---

## D. Ước lượng LB cho v19 — phân tích khoảng bất định

Công thức: `LB = 70 · mAP50_test + 30 · Accuracy_intent`.

| Giả định | Giá trị |
|---|---|
| Accuracy intent test | 1,0 (val = 1,0; **chưa kiểm chứng trên test**) |
| mAP50_test của liteN | chưa biết |
| Offset val→test (lịch sử) | 0,0043 … 0,0084 |
| val held-out thật của liteN | không đo được; ước lượng thô ≈ 0,9829 |

⇒ `mAP50_test ≈ 0,9829 − 0,005 ≈ 0,9779` ⇒ **LB ≈ 98,45**.

Khoảng hợp lý: **98,35 – 98,60**. Nếu intent test mất 1 câu (accuracy 0,99975)
thì trừ thêm 0,0075 điểm — không đáng kể.

**So với v17 = 98,33553:** mức tăng kỳ vọng chỉ **+0,02 … +0,26 điểm**, tức
**rất nhỏ** và có thể âm nếu conf 0.0005 bất lợi hơn 0.0001 (B8).

> **Kết luận thực dụng:** v19 nhiều khả năng **không phải bước tiến đáng kể** so với
> v17/v18. Giá trị chính của việc nộp v19 là **đo được hệ số val→LB** và **xác nhận
> ảnh hưởng của việc đổi conf**, chứ không phải đạt điểm cao hơn.