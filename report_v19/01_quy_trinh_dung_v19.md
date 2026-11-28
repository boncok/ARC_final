# 01 — Tái hiện quy trình dựng `submission_kd_v19.csv`

Tài liệu này trả lời câu hỏi: **chính xác những việc gì đã được làm, theo thứ tự nào,
bằng lệnh nào, để cho ra file `submission_kd_v19.csv`?**

Mọi lệnh dưới đây là **bản ghi lại từ session** (không được chạy lại trong quá trình lập
báo cáo này). Chúng được đặt trong khối `bash` để có thể sao chép, nhưng **việc chạy lại
sẽ ghi đè dữ liệu** — xem cảnh báo ở cuối file.

---

## 1. Bối cảnh: bài toán và ràng buộc

Trích `work/rules.txt` (bản text của slide đề thi):

```
Parameters detection: Tối đa 200.000 tham số
Quantization (Model INT8): Tối đa 1,5 MB
Input image: Tối đa 320 × 240
Inference detection: Không ensemble / TTA
Latency: Chung kết ≤ 10 giây
Pretrained: Được dùng, phải khai báo
Điểm vòng bảng = 70 × mAP50 + 30 × Accuracy
```

Hai nhiệm vụ độc lập:

| Nhiệm vụ | Metric | Trọng số | Model |
|---|---|---|---|
| DETECTION — 7 lớp vật thể, 4.000 ảnh test | mAP50 | 70 | YOLO tự thiết kế ≤ 200k params |
| INTENT — 5 nhãn, 4.000 câu hỏi tiếng Việt không dấu | Accuracy | 30 | TextCNN 41.429 params |

7 lớp: `bottle, cup, phone, book, mouse, box, toy_car` (`configs/classes.txt`, `work/ds_all/data.yaml`).
5 intent: `COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE`.

Vì intent đạt `val_acc = 1.0` (`results/textcnn_metrics.json`), nhóm làm quy ước
**LB ≈ 70 · mAP50_test + 30**, tức mỗi +0,001 mAP50 ≈ +0,07 điểm LB.

---

## 2. Môi trường thực thi

```
Python : F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe
torch  : 2.9.1+xpu        (Intel Arc GPU, device="xpu:0")
ultralytics : 8.4.198     (bản stock, KHÔNG phải fork tự sửa)
```

Ba biến môi trường luôn phải có:

| Biến | Giá trị | Lý do |
|---|---|---|
| `PYTHONPATH` | `…/work/pysandbox` (đôi khi thêm `;work`) | nạp `sitecustomize.py` thay `multiprocessing.pool.ThreadPool` bằng thread-pool tương thích sandbox Windows |
| `MPLCONFIGDIR` | `work/mpl` | tránh matplotlib ghi vào home |
| `YOLO_CONFIG_DIR` | `work/ultralytics` | tránh ultralytics ghi settings vào home |

`PYTHONPATH` phải chứa `work/` khi **nạp checkpoint**, vì `torch.load(weights_only=False)`
cần import được class `lite_head.DetectLite` để unpickle. Thiếu → `ModuleNotFoundError:
No module named 'lite_head'`. Đây là lý do `work/build_sub.py` tồn tại (xem mục 6).

Hai patch chạy trong mọi tiến trình train:

- `solution/lib/xpu_patch.py` — đưa NMS về CPU. Intel Arc không có kernel NMS nhanh;
  TorchNMS fallback vòng lặp phía device (~1,3 s/ảnh @1024px). Với ≤300 box thì CPU
  chỉ mất vài µs. In dấu `[xpu_patch] NMS patched to CPU` ở đầu mọi log.
- `work/thread_loader.py:66` `patch_infinite_loader(workers=6, prefetch=4)` — sandbox
  chặn `multiprocessing.Pipe` nên `workers>0` của DataLoader không chạy được. Patch này
  thay `InfiniteDataLoader.__iter__` bằng 1 pool thread gọi `dataset.__getitem__` +
  1 producer thread ghép batch đẩy vào `queue.Queue(maxsize=4)`, để **overlap augment
  (CPU) với forward/backward (XPU)**. Chỉ áp dụng khi `dataset.augment=True`
  (tức tập train, không phải val).

---

## 3. Bảng toàn bộ các run trong chuỗi lite

Cột "imgsz thực" là giá trị **sau khi ultralytics hiệu chỉnh** (xem F1 trong README).
Cột clean-val đo bằng `work/eval_many.py --conf 0.0001 --iou 0.65 --imgsz 240x320`.

| Run | Khởi tạo từ | ep | lr0 | seed | imgsz khai báo → thực | data | KD | Tham số | clean-val mAP50 / 50-95 | Dùng cho |
|---|---|---|---|---|---|---|---|---|---|---|
| `q_liteA` | `work/init_liteA.pt` | 280 | 0.01 | 2024 | 320 → 320 | ds_local | dis 2.0 + cls 0.5 | 198.913 | 0,9760 / 0,8532 | **v15** (LB 97.92021) |
| `q_liteE` | `work/init_liteB.pt` | 280 | auto→0.01 | 2024 | 320 → 320 | ds_local | dis 2.0 | 196.749 | — (trainer-val 0,97847) | nền liteB |
| `q_liteF` | `q_liteE/last` | 120 | 0.004 | 999 | 320 → 320 | ds_local | dis 2.0 | 196.749 | 0,9799 / 0,8752 | soup_v17 |
| `q_liteG` | `soup_v17.pt` | 120 | 0.0035 | 1234 | 320 → 320 | ds_local | dis 2.0 | 196.749 | 0,9788 / 0,8756 | soup_v18 |
| `q_liteH` | `init_liteB.pt` | 400 (kill @136) | 0.01 | 31415 | 320 → 320 | ds_local | dis 2.0 | 196.749 | 0,9765 / 0,8531 | body cho liteI |
| `q_liteI` | `q_liteH/last` | 200 | 0.005 | 4242 | 320 → 320 | ds_local | **không** | **359.253 ❌** | 0,9843 / 0,8839 | chỉ lấy body |
| `q_liteJ` | `q_liteI/last` | 160 | 0.006 | 777 | 320 | ds_local | không | assert fail ×2 | — | chết, không dùng |
| `q_liteK` | `q_liteI/last` | 160 | 0.006 | 777 | 320 → 320 | ds_local | không | 196.749 | **0,9825 / 0,8779** | **v18** (89.298 box) |
| `q_liteM` | `q_liteK/best` | 160 | 0.005 | 4242 | **240×320 → 320** | ds_local | không | 196.749 | **0,9829 / 0,8803** (last) | nền liteN |
| **`q_liteN`** | `q_liteM/last` | **240** | **0.004** | **909** | **240×320 → 320** | **ds_all (6.000)** | không | **196.749** | **0,9851 / 0,8864** (last) | **v19** (91.163 box) |
| `q_liteO` | `q_liteN/last` | 240 (huỷ @18) | 0.004 | 2024 | 240×320 → 320 | ds_all | không | 199.710 (cls 47) | — | không dùng |

Nguồn: `work/runs/<run>/args.yaml` (đối chiếu trực tiếp), `work/logs/eval_lite{K,M,N}.txt`,
`work/logs/q_lite*.log`, và các block tóm tắt session tại dòng 15244, 16437, 21536, 22538.

### Các mốc LB đã biết (từ ảnh chụp bảng xếp hạng trong session)

| Submission | Model | LB thực |
|---|---|---|
| v6 | `p2s_a` (192.285 params, kiến trúc cũ) | 94,88318 |
| v14 | `soup_v14` | 96,64260 |
| v15 | `q_liteA/best` | **97,92021** |
| v16 | `soup_v16` | **98,28643** |
| v17 | `soup_v18` | **98,33553** |
| v18 | `q_liteK/best` | chưa nộp trong session |
| **v19** | **`q_liteN/last`** | **chưa nộp — kỳ vọng 98,45–98,6** |

Suy ra offset val→test dao động **0,0043 – 0,0084** tuỳ bản. Đây là nguồn bất định
chính của mọi ước lượng LB.

---

## 4. Bước 1–3: tạo nền kiến trúc liteB

### 4.1. Chẩn đoán dung lượng đặt sai chỗ

Model cũ (192.285 params) có head `Detect` chuẩn chiếm **148.397 params (77%)**, riêng
nhánh box `cv2` đã 146.880 do 2 conv 3×3 64→64 × 3 mức, trong khi backbone chỉ 8/16/16 kênh.

### 4.2. Rebalance v1 → liteA (198.913 params)

Head viết lại thành `DetectLite` (box 24 / cls 48, conv 3×3 thường) = 54.957 params,
backbone nâng lên (16,32,40,48). Kết quả: **q_kdB 0,9604 → q_liteA 0,9760 = +0,0156 mAP50**.
Đây là **bước tăng lớn nhất toàn bộ dự án**, và là lý do nhóm tiếp tục dồn dung lượng về body.

### 4.3. Rebalance v2 → liteB (196.749 params)

Đổi nhánh box sang **depthwise-separable** để nhả ~31k params, dồn sang body rộng hơn
(24,32,40,56). Head chỉ còn **23.341**, body **173.408**.

Sinh checkpoint khởi tạo:

```bash
CH=1 BOX=24 CLS=40 BOXDW=1 \
YAML=configs/yolo11_p2_liteB.yaml OUT=work/init_liteB.pt \
python work/build_lite_init.py
```

Sweep dung lượng đã chạy (`work/sweep_lite5.py`, `sweep_lite6.py`, `sweep_lite7.py`):

| channels | box / cls / dw | Tổng params |
|---|---|---|
| (16,32,40,48) | 24 / 48 / False | 198.913 (= liteA) |
| (16,32,40,48) | 32 / 64 / True | 181.737 |
| (16,32,48,56) | 16 / 32 / True | 197.797 |
| **(24,32,40,56)** | **24 / 40 / True** | **196.749 ← chốt** |
| (24,32,40,56) | 20 / 40 / True | 194.889 |
| (24,32,40,56) | 24 / 32 / True | 193.725 |
| (20,32,40,56) | 16 / 32 / False | 206.949 ❌ vượt trần |

Chi tiết kiến trúc: [02_kien_truc_va_ngan_sach_tham_so.md](02_kien_truc_va_ngan_sach_tham_so.md).

---

## 5. Bước 4–8: chuỗi fine-tune đi tới liteN

### 5.1. `q_liteH` — from-scratch 400 ep, bị kill

```bash
MODEL=work/init_liteB.pt EPOCHS=400 NAME=q_liteH SEED=31415 SAVE_PERIOD=25 \
bash work/run_lite.sh
```

`work/run_lite.sh` hardcode `TEACHER=models/teacher_q_m320_best.pt OFFSET=1 DIS=2.0
DISCLS=0.5 LITE=1 BOX=24 CLS=48` — **phải override `BOX/CLS/BOXDW` bằng env ngoài**,
nếu không head sai cấu hình. Run bị kill ở epoch 136/400 (47,83 s/epoch, tổng 6.505,5 s).

### 5.2. Resume thất bại → ra đời `train_lite2.py`

`work/resume_liteH.py` gọi `YOLO(last.pt).train(resume=True)` ném:

```
ValueError: loaded state dict contains a parameter group that doesn't match
the size of optimizer's group
```

Nguyên nhân: checkpoint KD lưu **student-only**, còn optimizer có thêm tham số của
projector ⇒ không thể resume trực tiếp một run có KD.

Giải pháp: viết `work/train_lite2.py` — **fine-tune với lịch cosine mới**, không resume
optimizer, không swap head (model từ ckpt đã có sẵn `DetectLite`).

### 5.3. `q_liteI` — 200 ep, và lỗi head swap nghiêm trọng

```bash
MODEL=work/runs/q_liteH/weights/last.pt EPOCHS=200 NAME=q_liteI LR0=0.005 SEED=4242 \
PYTHONPATH=…/work/pysandbox MPLCONFIGDIR=work/mpl YOLO_CONFIG_DIR=work/ultralytics \
python work/train_lite2.py 2>&1 | tee work/logs/q_liteI.log
```

**Không có `CUSTOM=1`.** Hậu quả: ultralytics trainer luôn dựng lại model từ
`self.model.yaml`; yaml ghi `Detect` nên head trở thành `Detect` chuẩn
(**185.845 params**), state_dict của liteH (head `DetectLite`) chỉ khớp một phần
(`Transferred 595/631 items`) ⇒ **head random init**.
Tổng **359.253 params — vượt trần 1,8 lần, không nộp được**.

> Số liệu đối chiếu: `work/logs/q_liteI.log` ghi
> `YOLO11_p2_liteB summary: 231 layers, 359,253 parameters, 359,237 gradients, 5.4 GFLOPs`.
> Session lại báo **364.917 / head 191.509** (đo từ checkpoint bằng script inspect
> riêng). Chênh 5.664, chưa giải thích được — xem B5 trong
> [06_phan_tich_phan_bien.md](06_phan_tich_phan_bien.md). Kết luận "không hợp lệ"
> đúng trong cả hai trường hợp.

Giá trị giữ lại:
1. **Body đã train rất tốt** → làm điểm khởi đầu cho liteK.
2. **Bằng chứng trần dung lượng**: cùng body 173.408, head `Detect` 185.845 đạt
   0,9843 so với head lite 23.341 đạt 0,9825 ⇒ chênh ~0,0018. Nhưng đây **chưa phải
   bằng chứng sạch** vì khác số epoch train head và khác phân bổ box/cls
   (xem B4 trong [06](06_phan_tich_phan_bien.md)).

### 5.4. `soup_v19.pt` — không đóng góp gì cho v19

```bash
python work/soup_search.py \
  work/soups/soup_v18.pt work/runs/q_liteH/weights/last.pt \
  work/runs/q_liteH/weights/epoch125.pt work/runs/q_liteF/weights/best.pt … \
  --conf 0.0005 --iou 0.65 --out work/soups/soup_v19.pt
```

Kết quả (`work/logs/soup_v19.log`): `BEST ['soup_v18.pt'] [1] 0.9805 0.8769`
⇒ **soup không cải thiện**, file lưu ra chỉ là bản sao của soup_v18.

Lần soup đầu **FAIL** vì trộn lẫn liteI (head `Detect` 64ch 3×3) vào:

```
size mismatch … model.26.cv2.2.1.conv.weight [24,40,1,1] vs [64,64,3,3]
```

> ⚠️ **Bẫy đặt tên:** `work/soups/soup_v19.pt` **không phải** model của
> `submission_kd_v19.csv`. Số hiệu soup và số hiệu submission lệch nhau từ đây.
> Model thật của v19 là `q_liteN/weights/last.pt`.

### 5.5. Hai lần `q_liteJ` chết, và bản sửa `BOX_DW`

| Lần | Env | Lỗi |
|---|---|---|
| 1 | `CUSTOM=1 BOX=24 CLS=48` (thiếu `BOX_DW`) | `assert p <= 200_000` — 230.565 params |
| 2 | `CUSTOM=1 BOX=24 CLS=48 BOX_DW=1` | `assert` — 200.157 params (vượt 157) |

Sửa `work/lite_trainer.py`: thêm dòng 18
`BOX_DW = os.environ.get("BOX_DW", "1") == "1"` và truyền `box_dw=BOX_DW` vào `DetectLite`.
Cấu hình đúng duy nhất dưới trần: **box 24 / cls 40 / dw True = 23.341 head, 196.749 tổng**.
Tên run `q_liteJ` bị bỏ, không dùng lại.

### 5.6. `q_liteK` — 160 ep, model hợp lệ đầu tiên của nhánh liteI

```bash
MODEL=work/runs/q_liteI/weights/last.pt CUSTOM=1 BOX=24 CLS=40 BOX_DW=1 \
EPOCHS=160 LR0=0.006 NAME=q_liteK SEED=777 \
PYTHONPATH=…/work/pysandbox MPLCONFIGDIR=work/mpl YOLO_CONFIG_DIR=work/ultralytics \
python work/train_lite2.py > work/logs/q_liteK.log 2>&1
```

Log xác nhận:
```
[lite-trainer] swapped head det_ch=[24, 32, 40] box=24 cls=40 params=23341 restored=121 missing=133 unexpected=121
[lite-trainer] total params=196749
```
`restored=121 / missing=133` nghĩa là head liteI (Detect chuẩn) **không tương thích** ⇒
head lite được khởi tạo lại và học từ đầu trong 160 ep. Body vẫn giữ weight tốt.

Kết quả: clean-val **0,9825 / 0,8779** (A 0,9822 · B 0,9829), **+0,0020** so với soup_v18.
→ dựng `submission_kd_v18.csv` (89.298 box).

`soup_v20` (liteK best/last/ep150/ep140 + soup_v18) → BEST chỉ `best.pt`; trộn soup_v18
cho **0 detection** (khác lineage head) ⇒ bỏ.

### 5.7. `q_liteM` — 160 ep, thử "native 240×320" (không thành công)

```bash
MODEL=work/runs/q_liteK/weights/best.pt CUSTOM=1 BOX=24 CLS=40 BOX_DW=1 \
EPOCHS=160 LR0=0.005 NAME=q_liteM SEED=4242 IMGSZ=240x320 \
… python work/train_lite2.py > work/logs/q_liteM.log 2>&1
```

Session tuyên bố đổi sang native 240×320 giúp mAP50-95 +0,0024. **Log bác bỏ:**

```
WARNING updating to 'imgsz=320'. 'train' and 'val' imgsz must be an integer,
while 'predict' and 'export' imgsz may be a [h, w] list or an integer
```

`q_liteM` train ở **320×320 y hệt `q_liteK`**. Khác biệt thật sự chỉ là:
thêm 160 ep, lr 0,006 → 0,005, seed 777 → 4242, khởi đầu từ `liteK/best`.
Mức tăng +0,0004 mAP50 nằm trong **nhiễu seed**.

Kết quả: last **0,9829 / 0,8803** (A 0,9804 · B 0,9854); best 0,9825 / 0,8800.
`soup_v21` → BEST `['last.pt']` 0,9822 / 0,8801, không ăn.

### 5.8. `q_liteN` — 240 ep trên toàn bộ 6.000 ảnh ⇒ model của v19

```bash
MODEL=work/runs/q_liteM/weights/last.pt CUSTOM=1 BOX=24 CLS=40 BOX_DW=1 \
EPOCHS=240 LR0=0.004 NAME=q_liteN SEED=909 IMGSZ=240x320 DATA=work/ds_all/data.yaml \
PYTHONPATH=…/work/pysandbox MPLCONFIGDIR=work/mpl YOLO_CONFIG_DIR=work/ultralytics \
python work/train_lite2.py > work/logs/q_liteN.log 2>&1
```

Log xác nhận:
```
[lite-trainer] swapped head det_ch=[24, 32, 40] box=24 cls=40 params=23341 restored=157 missing=133 unexpected=157
[lite-trainer] total params=196749
WARNING updating to 'imgsz=320'. …
```

| Chỉ số | Giá trị |
|---|---|
| Số epoch thực chạy | 240/240 |
| Tổng thời gian | 5.487,66 s ≈ **91,5 phút** |
| Tốc độ | 22,87 s/epoch · 94 iteration/epoch (6.000 / 64 = 93,75) |
| Bộ nhớ XPU | ~2,75 GB |
| `best.pt` | epoch **216** (theo fitness 0,1·mAP50 + 0,9·mAP50-95 = 0,883855) |
| Epoch tốt nhất theo mAP50 | 102 (0,98232) — **không phải** `best.pt` |
| `last.pt` | epoch 240, fitness 0,883387, trainer-val mAP50 0,98182 |
| MD5 | `best.pt` ≠ `last.pt` (đã kiểm tra) |

Eval clean-val (`work/logs/eval_liteN.txt`):
```
last.pt   0.9851   0.8864   A 0.9838  B 0.9865   14873 box
best.pt   0.9850   0.8858   A 0.9834  B 0.9866   15152 box
```

Eval "mon" (`work/eval_mon.py`, 92 ảnh):
```
q_liteN/last.pt   0.9888  0.8749   3867 box
q_liteM/last.pt   0.9888  0.8745   3573 box
q_liteK/best.pt   0.9865  0.8718   3708 box
soup_v18.pt       0.9774  0.8653   4347 box
```

> ⚠️ **Cả hai phép đo trên đều không held-out đối với liteN.** `ds_all` chứa toàn bộ
> 320 ảnh clean-val **và** toàn bộ 92 ảnh mon. Xem F2/F3 trong README và
> [04_du_lieu_va_giao_thuc_do.md](04_du_lieu_va_giao_thuc_do.md).

Chọn `last.pt` (không phải `best.pt`) là **quyết định đúng**, vì `val` của `ds_all`
là `images/mon` ⊂ train nên `best.pt` được chọn trên dữ liệu đã thấy.

---

## 6. Bước 9: dựng file submission

```bash
cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI && \
MPLCONFIGDIR=work/mpl YOLO_CONFIG_DIR=work/ultralytics \
F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe work/build_sub.py \
  --weights work/runs/q_liteN/weights/last.pt \
  --out submission_kd_v19.csv \
  --cache work/predcache_v19.npz \
  > work/logs/build_v19.log 2>&1
```

`work/build_sub.py` chỉ là **shim 10 dòng**: chèn `work/pysandbox` và `work` vào
`sys.path`, `import lite_head` (để unpickle được `DetectLite`), rồi `runpy.run_path`
chạy `solution/scripts/09_build_sub_final.py` với nguyên argv.

Log kết quả (`work/logs/build_v19.log`):
```
[xpu_patch] NMS patched to CPU
raw: 179494 dets / 4000 imgs
post: 91163 dets (22.8/img) @ conf=0.0005 iou=0.65 max_det=100
wrote submission_kd_v19.csv
```

Chi tiết hậu xử lý: [05_hau_xu_ly_va_file_submission.md](05_hau_xu_ly_va_file_submission.md).

---

## 7. Bước 10: kiểm tra hợp lệ

```bash
sed -i 's/submission_kd_v18.csv/submission_kd_v19.csv/' work/check_v18.py
python work/check_v18.py
```

```
rows 8000 det 4000 intent 4000
boxes 91163 >=0.5 25172 oob 0 empty_img 0 max_per_img 100
intent dist Counter({'LOCATION': 802, 'LIST': 800, 'EXIST': 800, 'COUNT': 800, 'OUT_OF_SCOPE': 798})
class dist {0: 10863, 1: 15119, 2: 13746, 3: 11095, 4: 14665, 5: 7291, 6: 18384}
```

Tôi đã **đếm lại độc lập** bằng script stdlib chỉ đọc và xác nhận khớp từng con số.

Lưu ý: `work/check_v18.py:16` dùng biên `320.01 / 240.01` (dung sai 0,01) nên **không
phát hiện được box tràn biên dưới 0,01 px**. Với v19 số box ngoài biên thật = 0 nên
không ảnh hưởng, nhưng đây là lỗ hổng của trình kiểm tra.

---

## 8. Bước 11: việc đang làm dở khi session kết thúc

`q_liteO` — kiểm chứng giả thuyết "trần head":

```bash
MODEL=work/runs/q_liteN/weights/last.pt CUSTOM=1 BOX=24 CLS=47 BOX_DW=1 \
EPOCHS=240 LR0=0.004 NAME=q_liteO SEED=2024 IMGSZ=240x320 DATA=work/ds_all/data.yaml \
MOSAIC=0.5 MIXUP=0.1 CLOSE=40 MSCALE=0.25 … python work/train_lite2.py
```

Bảng dung lượng head cls (`work/param_cls.py`, chạy thật trong session):

| cls_ch | head params | tổng params | hợp lệ? |
|---|---|---|---|
| 40 (hiện tại) | 23.341 | 196.749 | ✅ còn dư 3.251 |
| 44 | 24.997 | 198.405 | ✅ |
| 45 | 25.426 | 198.834 | ✅ |
| 46 | 25.861 | 199.269 | ✅ |
| **47** | **26.302** | **199.710** | ✅ sát trần |
| 48 | 26.749 | 200.157 | ❌ vượt 157 |

Log liteO xác nhận `[lite-trainer] total params=199710`. Run bị **huỷ ở epoch 18/240**
theo lệnh người dùng; `work/runs/q_liteO/weights/` rỗng. Không có tiến trình train nào
còn chạy khi session kết thúc.

---

## 9. Cảnh báo khi tái hiện

Các lệnh trong tài liệu này **sẽ ghi dữ liệu** nếu chạy lại:

- `train_lite2.py` dùng `exist_ok=True` ⇒ **ghi đè** `work/runs/<NAME>/`.
- `build_sub.py` ghi đè file `--out` và `--cache`.
- `check_v18.py` bị `sed -i` **sửa tại chỗ** (đây chính là cách session đã làm).
- `soup_search.py` ghi `work/soups/_tmp.pt` và `--out`.

Trong quá trình lập báo cáo này **không lệnh nào ở trên được chạy**. Chỉ các phép
đọc/đếm chỉ đọc (stdlib, `-B`) được thực thi.