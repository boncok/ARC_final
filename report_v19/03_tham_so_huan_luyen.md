# 03 — Tham số huấn luyện và phân tích mã nguồn

Tài liệu này liệt kê **giá trị thật** của mọi hyperparameter của run sinh ra v19
(`q_liteN`), đối chiếu trực tiếp từ `work/runs/q_liteN/args.yaml`, rồi phân tích
5 file mã điều khiển quá trình train.

---

## 1. Bảng hyperparameter đầy đủ của `q_liteN`

Nguồn: `work/runs/q_liteN/args.yaml` (ultralytics tự ghi, là bản ghi đáng tin nhất).
Cột "hiệu lực" chỉ ra tham số **có thực sự tác động** lên detection hay không.

### 1.1. Model / dữ liệu / lịch train

| Tham số | Giá trị | Hiệu lực | Ghi chú |
|---|---|---|---|
| `model` | `work/runs/q_liteM/weights/last.pt` | ✅ | fine-tune, không phải from-scratch |
| `data` | `work/ds_all/data.yaml` | ✅ | 6.000 ảnh train, val = `images/mon` (92, **leak**) |
| `epochs` | **240** | ✅ | chạy đủ 240, 5.487,66 s |
| `patience` | **0** | ✅ | **tắt early stopping** — bắt buộc chạy hết lịch |
| `batch` | 64 | ✅ | 94 iteration/epoch |
| `imgsz` | khai báo `[240, 320]` → **thực tế 320** | ⚠️ | bị `check_imgsz(max_dim=1)` rút gọn — xem F1 |
| `rect` | `false` | ✅ | batch vuông, không rectangular |
| `fraction` | 1.0 | ✅ | dùng toàn bộ tập |
| `cache` | `ram` | ✅ | 6.000 ảnh 320×240×3 ≈ 1,38 GB RAM |
| `save_period` | 10 | ✅ | lưu `epoch{0,10,…,230}.pt` |
| `val` / `split` | `true` / `val` | ✅ | val mỗi epoch trên `images/mon` |
| `plots` | `false` | ✅ | tiết kiệm thời gian |
| `seed` | **909** | ✅ | |
| `deterministic` | `false` | ✅ | nhanh hơn, không tái lập bit-exact |
| `amp` | `true` | ✅ | mixed precision trên XPU |
| `device` | `xpu:0` | ✅ | Intel Arc |
| `workers` | **0** | ✅ | DataLoader gốc; thay bằng `thread_loader` (mục 3.3) |
| `exist_ok` | `true` | ⚠️ | **ghi đè run dir trùng tên** |
| `resume` | `false` | ✅ | lịch cosine mới, không nối optimizer |
| `freeze` | `null` | ✅ | không đóng băng lớp nào |
| `multi_scale` | **0.0** | ✅ | tắt random resize (liteO định bật 0.25) |
| `dropout` | 0.0 | ➖ | chỉ dùng cho classify head |
| `cls_remap` | `true` | ✅ | remap hàng cls theo tên lớp khi fine-tune khác dataset (stock 8.4.198) |

### 1.2. Optimizer và lịch learning rate

| Tham số | Giá trị | Hiệu lực | Ghi chú |
|---|---|---|---|
| `optimizer` | **MuSGD** | ✅ | hybrid Muon + SGD, stock ultralytics 8.4.198 |
| `lr0` | **0.004** | ✅ | |
| `lrf` | **0.01** | ✅ | lr cuối = lr0 × 0.01 = 4e-5 |
| `cos_lr` | `true` | ✅ | `one_cycle(1, lrf, epochs)` — cosine 1 → 0.01 |
| `momentum` | 0.937 | ✅ | `nesterov=True` |
| `weight_decay` | 0.0005 | ✅ | scale `× batch × accumulate / nbs` = ×64×1/64 = **1.0** ⇒ giữ 0.0005 |
| `warmup_epochs` | 2.0 | ✅ | 188 iteration đầu (2 × 94) |
| `warmup_momentum` | 0.8 | ✅ | momentum khởi điểm |
| `warmup_bias_lr` | 0.1 | ✅ | riêng nhóm bias; nhóm khác khởi điểm 0.0 |
| `nbs` | 64 | ✅ | nominal batch size, `accumulate = 1` |

**Cấu trúc MuSGD thực tế** (`ultralytics/engine/trainer.py:1197–1249`):

- `muon = 0.2`, `sgd = 1.0` — tức update = 0.2·Muon + 1.0·SGD, **không phải 50/50**.
- Muon chỉ áp dụng cho tham số có `ndim ∈ {2, 4}` (ma trận / conv filter) → nhóm `g[3]`.
- 4 nhóm gốc: `weight` (có decay), `bn` (decay 0), `bias` (decay 0), `muon` (có decay).
- **Nhánh cls của head (`cv3`) được nhân lr × 3** (`trainer.py:1236–1245`).
  Mỗi nhóm lại tách đôi (boosted / thường) ⇒ **8 param group**.

Bằng chứng thực nghiệm từ `work/runs/q_liteN/results.csv` (epoch 240):

```
lr/pg0 = 0.000120509   ← nhóm boosted: 0.004 × 3 × 0.01 = 0.00012
lr/pg1 = 4.01696e-05   ← nhóm thường:   0.004 × 1 × 0.01 = 0.00004
```

Đúng tỉ lệ 3:1, và đúng `lrf = 0.01`. Header có `lr/pg0 … lr/pg7` = 8 nhóm,
khớp suy luận từ mã nguồn.

> **Hệ quả ít ai để ý:** nhánh phân loại được học ở lr **0,012** trong khi phần còn lại
> 0,004. Với head cls chỉ 40 kênh, đây là một lựa chọn khá mạnh tay — có thể là lý do
> `cls_loss` của liteN dao động nhiều (0,399–0,566) trong khi `box_loss` ổn định.

### 1.3. Trọng số loss

| Tham số | Giá trị | Hiệu lực | Ghi chú |
|---|---|---|---|
| `box` | **7.5** | ✅ | mặc định ultralytics |
| `cls` | **0.5** | ✅ | mặc định |
| `dfl` | **1.5** | ✅ | mặc định |
| `cls_pw` | 0.0 | ➖ | không dùng class weighting |
| `distill_model` | **null** | ✅ | **liteN KHÔNG dùng KD** |
| `dis` | 6.0 | ➖ | giá trị mặc định, vô nghĩa vì `distill_model=null` |
| `dis_cls`, `dlog`, `dgrad`, `dlam` | mặc định | ➖ | chỉ có tác dụng khi bật KD |

**Điểm quan trọng:** biến env `BOX=24 CLS=40` trong lệnh train **không phải** trọng số
loss — chúng là **bề rộng kênh của head** (`BOX_CH`, `CLS_CH` trong `lite_trainer.py:16–17`).
`train_lite2.py:33` gán `os.environ["BOX"], os.environ["CLS"] = BOX, CLS` rồi
`lite_trainer.py` đọc lại. Trọng số loss vẫn là 7.5 / 0.5 / 1.5 mặc định.

Đây là **chỗ dễ nhầm lẫn nhất của toàn bộ pipeline**: cùng tên `BOX`/`CLS` nhưng
hai ngữ nghĩa khác nhau. Trong `args.yaml` ta thấy `box: 7.5, cls: 0.5` (loss) trong
khi log in `box=24 cls=40` (kênh head).

### 1.4. Augmentation

| Tham số | Giá trị | Hiệu lực | Ghi chú |
|---|---|---|---|
| `mosaic` | **0.4** | ✅ | 40% số mẫu ghép 4 ảnh |
| `close_mosaic` | **25** | ✅ | 25 epoch cuối tắt mosaic (ep 216–240) |
| `mixup` | **0.08** | ✅ | 8% trộn 2 ảnh |
| `cutmix` | 0.0 | ➖ | tắt |
| `copy_paste` | 0.0 | ➖ | tắt (cần segment mask) |
| `scale` | **0.7** | ✅ | random scale ∈ [0.3, 1.7] — **rất mạnh** |
| `translate` | 0.15 | ✅ | ±15% kích thước ảnh |
| `degrees` | 5.0 | ✅ | xoay ±5° |
| `shear` | 0.0 | ➖ | |
| `perspective` | 0.0 | ➖ | |
| `fliplr` | 0.5 | ✅ | lật ngang 50% |
| `flipud` | 0.0 | ➖ | **đúng đắn** — lật dọc phá vỡ ngữ cảnh "đồ vật đặt trên bàn" |
| `hsv_h` | 0.015 | ✅ | jitter hue ±1.5% |
| `hsv_s` | 0.7 | ✅ | jitter saturation ±70% |
| `hsv_v` | 0.4 | ✅ | jitter value ±40% |
| `bgr` | 0.0 | ➖ | không hoán kênh màu |
| `erasing` | **0.15** | ❌ **NO-OP** | chỉ dùng trong `classify_augmentations` (`augment.py:3067`) |
| `auto_augment` | `randaugment` | ❌ **NO-OP** | chỉ dùng cho classification (`augment.py:2978`) |

> **Phát hiện:** `erasing=0.15` và `auto_augment=randaugment` được truyền vào mọi run
> lite nhưng **hoàn toàn không có tác dụng** với detection. Chúng chỉ xuất hiện trong
> `classify_augmentations()`, không nằm trong `v8_transforms()`. Nhóm làm đã tinh chỉnh
> một tham số chết. Không gây hại, nhưng làm nhiễu mọi so sánh "augmentation khác nhau".

### 1.5. Tham số validation (khác với tham số dựng submission!)

| Tham số | Giá trị val của trainer | Giá trị dựng submission |
|---|---|---|
| `conf` | **0.01** | **0.0005** |
| `iou` (NMS) | **0.7** | **0.65** (tầng 2), 0.9 (tầng 1) |
| `max_det` | **100** | 300 → 100 |
| `imgsz` | 320 → canvas vuông | 320 → letterbox 256×320 |

**Đây là lý do không được so số mAP50 trong `results.csv` với số của `eval_many.py`.**
Ví dụ liteN: `results.csv` ep240 = 0,98182 nhưng `eval_many` = 0,9851. Khác biệt đến từ
conf (0.01 vs 0.0001), IoU NMS (0.7 vs 0.65), và lượng padding.

---

## 2. Ánh xạ biến môi trường → đối số train

`work/train_lite2.py:18–27`:

| Env | Mặc định | Đích | Giá trị dùng cho liteN |
|---|---|---|---|
| `MODEL` | `work/runs/q_liteH/weights/last.pt` | `YOLO(MODEL)` | `q_liteM/weights/last.pt` |
| `EPOCHS` | 200 | `epochs` | 240 |
| `NAME` | `q_liteI` | `name` | `q_liteN` |
| `LR0` | 0.005 | `lr0` | 0.004 |
| `SEED` | 4242 | `seed` | 909 |
| `DATA` | `work/ds_local/data.yaml` | `data` | `work/ds_all/data.yaml` |
| `CUSTOM` | `0` | bật `LiteDetectionTrainer` | **1** |
| `BOX` | 24 | `BOX_CH` của head | 24 |
| `CLS` | 48 | `CLS_CH` của head | **40** |
| `BOX_DW` | (đọc trong `lite_trainer.py`, mặc định 1) | `box_dw` | 1 |
| `IMGSZ` | `320` | `imgsz` (hỗ trợ `HxW`) | `240x320` → **bị rút về 320** |
| `WORKERS` | 6 | số thread prefetch | 6 (mặc định) |
| `SCALE` | 0.7 | `scale` | 0.7 |
| `MOSAIC` | 0.4 | `mosaic` | 0.4 |
| `MIXUP` | 0.08 | `mixup` | 0.08 |
| `ERASING` | 0.15 | `erasing` (no-op) | 0.15 |
| `CLOSE` | 25 | `close_mosaic` | 25 |
| `MSCALE` | 0.0 | `multi_scale` | 0.0 |

Các env `SCALE/MOSAIC/MIXUP/ERASING/CLOSE/MSCALE` **được thêm vào ở lần chạy liteO**
(session dòng 24010 sửa `train_lite2.py` bằng `tools.edit`). Trước đó chúng hardcoded.
Nghĩa là: **liteN chạy với bản `train_lite2.py` cũ**, nhưng vì các giá trị truyền vào
trùng đúng giá trị hardcoded nên `args.yaml` của liteN vẫn phản ánh chính xác.

Đối chiếu `args.yaml` liteN: `scale 0.7, mosaic 0.4, mixup 0.08, erasing 0.15,
close_mosaic 25, multi_scale 0.0` ✅ khớp.

---

## 3. Phân tích 5 file mã then chốt

### 3.1. `work/train_lite2.py` (51 dòng) — driver fine-tune

```python
sys.path.insert(0, str(OUT / "solution/lib"))   # để import xpu_patch, detlib
sys.path.insert(0, str(OUT / "work"))           # để import lite_head, thread_loader
os.chdir(OUT)
import xpu_patch                                 # NMS → CPU
import thread_loader
thread_loader.patch_infinite_loader(workers=6, prefetch=4)
import lite_head                                 # đăng ký class để unpickle
from ultralytics import YOLO
```

Thứ tự import **có chủ đích**: `xpu_patch` phải nạp trước khi train; `lite_head` phải
nạp trước `YOLO(MODEL)` để `torch.load` unpickle được `DetectLite`.

Điểm mạnh:
- Tách hẳn khỏi `train_kd.py` (vốn không resume được run KD) — giải pháp đúng cho
  lỗi `optimizer param group mismatch`.
- `CUSTOM=1` → dùng `LiteDetectionTrainer` có `assert p <= 200_000`, chốt chặn hợp lệ
  ngay tại thời điểm dựng model thay vì phát hiện sau khi train 2 giờ.

Điểm yếu:
1. **Mặc định `CUSTOM=0` là một cái bẫy.** Giá trị mặc định an toàn phải là `1`,
   hoặc phải assert khi head không phải `DetectLite`. Chính mặc định này đã phá liteI.
2. **Dòng 49 lỗi:** `print("PARAMS", sum(p.numel() for p in (r.model.ema or r.model).parameters()))`
   — `m.train()` trả về `DetMetrics`, không có `.model`. Cả 4 run liteI/K/M/N đều
   `Traceback … AttributeError: 'DetMetrics' object has no attribute 'model'`
   **sau khi** in `TRAIN_DONE`. Train và lưu weight vẫn hoàn tất đúng; chỉ mất dòng
   in PARAMS/RESULTS. Đây là lý do session phải đo params bằng script inspect riêng
   (và có thể là nguồn gốc con số 364.917 mâu thuẫn với 359.253 trong log).
3. `IMGSZ` hỗ trợ cú pháp `HxW` nhưng **không kiểm tra cảnh báo** của ultralytics ⇒
   người chạy tưởng đã train native trong khi thực tế không phải (F1).
4. `exist_ok=True` + `NAME` cố định ⇒ chạy lại là ghi đè mất run cũ.

### 3.2. `work/lite_trainer.py` (49 dòng) — swap head + chốt chặn hợp lệ

Điểm mạnh:
- `assert p <= 200_000` (dòng 47) — **fail fast**, đã cứu 2 lần chạy sai (liteJ).
- In `restored / missing / unexpected` cho head ⇒ phát hiện được head không tương thích.
- `lite.stride = old.stride.clone()` và `lite.bias_init()` — xử lý đúng thứ tự
  (stride phải có trước khi `bias_init` tính log bias).
- Xử lý `weights` có thể là `nn.Module` **hoặc** đường dẫn (dòng 35–39) — sửa lỗi
  `'DetectionModel' object has no attribute 'seek'` từng gặp.

Điểm yếu:
- `strict=False` + chỉ in số lượng, **không assert** `missing == 0`. Nếu head nguồn
  tương thích một phần, weight sẽ bị nạp lẫn lộn âm thầm. Nên in rõ danh sách key
  missing khi chúng không phải toàn bộ head.
- `BOX_CH/CLS_CH/BOX_DW` đọc từ env **ở mức module** (dòng 16–18), không phải trong
  `get_model`. Nếu một tiến trình đổi env sau khi import, giá trị không cập nhật.
  Trong pipeline hiện tại thì vô hại (mỗi run một tiến trình).

### 3.3. `work/thread_loader.py` — prefetch không dùng multiprocessing

`patch_infinite_loader(workers=6, prefetch=4)` (dòng 66) thay `__iter__` và `reset`
của `InfiniteDataLoader`. Chỉ áp dụng khi `dataset.augment=True`:

```python
if not getattr(self.dataset, "augment", False):
    yield from orig_iter(self)
    return
```

⇒ tập val vẫn đi đường gốc (không augment, không cần prefetch).

Kiến trúc: `ThreadPoolExecutor(6)` gọi `__getitem__` song song → 1 producer thread
ghép batch bằng `default_collate` → `queue.Queue(maxsize=4)` → main thread lấy batch
và chạy XPU. Nhờ GIL được giải phóng trong numpy/cv2, augment CPU vẫn overlap với GPU.

Đây là mảnh ghép **bắt buộc** để ultralytics chạy được trong môi trường sandbox này
(cả `train_kd.py:20` và `train_lite2.py:14` đều gọi). Nó không phải nguồn tăng tốc
giữa các run — xem bảng thời gian đo được ở mục 5.

Rủi ro: `ThreadPoolExecutor` + `queue` không có cơ chế xử lý exception trong worker
ngoài việc producer thread chết âm thầm → main thread có thể treo ở `queue.get()`.
Trong thực tế các run đều hoàn tất nên chưa kích hoạt.

### 3.4. `solution/lib/xpu_patch.py` — NMS trên CPU

```python
_orig_nms = un.TorchNMS.__dict__["nms"].__func__
def _nms_cpu(boxes, scores, iou_threshold):
    if boxes.device.type == "xpu":
        idx = _orig_nms(boxes.cpu(), scores.cpu(), iou_threshold)
        return idx.to(device)
    return _orig_nms(boxes, scores, iou_threshold)
un.TorchNMS.nms = staticmethod(_nms_cpu)
```

Đúng và cần thiết: Arc không có kernel NMS, fallback device-side mất ~1,3 s/ảnh @1024px.
Với ≤300 box, CPU mất vài µs. Patch này ảnh hưởng **cả val lẫn predict**, nên mọi
số đo đều nhất quán về mặt NMS.

Lưu ý: patch ở mức `ultralytics.utils.nms.TorchNMS`, tức là **toàn cục cho tiến trình**.
Nếu một script khác import `detlib` mà không import `xpu_patch`, NMS sẽ chậm hơn nhiều
nhưng **kết quả không đổi** (cùng thuật toán).

### 3.5. `work/pysandbox/sitecustomize.py` — tương thích sandbox Windows

Thay `multiprocessing.pool.ThreadPool` bằng lớp drop-in dùng
`concurrent.futures.ThreadPoolExecutor`, vì sandbox chặn named pipe của Windows.
Được nạp tự động qua `PYTHONPATH=work/pysandbox`.

Cài đặt đủ các phương thức `map / imap / imap_unordered / apply_async / close / join /
terminate`. Đây là mảnh ghép bắt buộc để ultralytics chạy được trong môi trường này.

---

## 4. Teacher và KD — đã dùng ở đâu, không dùng ở đâu

| Run | KD? | Cấu hình |
|---|---|---|
| liteA | ✅ | `kd_aligned2.install2(offset=1, dis=2.0, dis_cls=0.5)` |
| liteE, F, G, H | ✅ | `distill_model=models/teacher_q_m320_best.pt`, `dis=2.0` |
| **liteI, K, M, N, O** | ❌ | `distill_model=null` |

Teacher: `models/teacher_q_m320_best.pt` — YOLO11m, nc=7, 40.507.884 byte,
stride [8,16,32], Detect ở lớp [16,19,22]. Bản đồ tầng (đo bằng hook, `work/t_layers.py`):

| Teacher layer | Kênh | Grid @320 | Stride |
|---|---|---|---|
| 1 | 128 | 80×80 | 4 |
| **2 (C3k2)** | **256** | **80×80** | **4** ← dùng cho KD mức P2 |
| 4 | 512 | 40×40 | 8 |
| 16 (neck P3) | 256 | 40×40 | 8 |
| 19 (P4) | 512 | 20×20 | 16 |
| 22 (P5) | 512 | 10×10 | 32 |

Student liteB: Detect ở [19,22,25] ↔ P2/P3/P4. Ghép căn mức:
student 22 (P3, 32ch) ↔ teacher 16 (256ch); student 25 (P4, 40ch) ↔ teacher 19 (512ch);
student 19 (P2, 24ch) ↔ teacher 2 (256ch, cùng grid 80×80).

`work/kd_aligned3.py` cài đặt KD 3 tầng với projector
`Conv2d(24→256,1) + ReLU + Conv2d(256→256,1)` = **430.080 params chỉ lúc train**
(không tính vào ngân sách 200k vì không nằm trong student).

**KD mức P2 đã thử và THẤT BẠI** (`work/train_kd3.py`, SMOKE=1, 2 ep từ soup_v18):

```
train/box 4.28  (bình thường ~0.98)
train/cls 7.76
train/dfl 4.62
dis       3.31
val mAP50 = 0 (ep1), 3e-05 (ep2)
```

Nguyên nhân: `F.mse_loss(s, t) * dis_p2` với `dis_p2=1.0` trên map 256ch × 80×80 và
projector khởi tạo ngẫu nhiên ⇒ magnitude lấn át detection loss (~16).
`work/diag_kd3.py` xác nhận wrapper **không** làm đổi trọng số student (max diff 0.0)
và ghép tầng **đúng** — nên đây thuần túy là lỗi cân bằng loss, không phải lỗi alignment.

Hướng sửa chưa thử: `dis_p2 = 0` hoặc `0.05`, `dis ≈ 0.5`, hoặc chuẩn hoá L2/cosine.

> **Đánh giá:** quyết định gác KD lại để ưu tiên lever đã đo được là **hợp lý** tại
> thời điểm đó (1 slot GPU). Nhưng hệ quả là **liteN — model tốt nhất — không hưởng
> lợi gì từ teacher 40 MB**, trong khi liteA…liteH thì có. Chuỗi fine-tune 4 thế hệ
> không KD có nguy cơ **quên dần** tri thức teacher (catastrophic forgetting nhẹ),
> thể hiện qua việc mAP50-95 của liteH (0,8531) thấp hơn hẳn liteF (0,8752).

---

## 5. Bảng so sánh tham số giữa các run fine-tune cuối

| | liteI | liteK | liteM | **liteN** | liteO (huỷ) |
|---|---|---|---|---|---|
| init | liteH/last | liteI/last | liteK/best | **liteM/last** | liteN/last |
| epochs | 200 | 160 | 160 | **240** | 240 |
| lr0 | 0.005 | 0.006 | 0.005 | **0.004** | 0.004 |
| seed | 4242 | 777 | 4242 | **909** | 2024 |
| CUSTOM | **0 ❌** | 1 | 1 | **1** | 1 |
| box / cls / dw | – (Detect) | 24/40/1 | 24/40/1 | **24/40/1** | 24/**47**/1 |
| params | 359.253 ❌ | 196.749 | 196.749 | **196.749** | 199.710 |
| imgsz khai báo | 320 | 320 | 240×320 | **240×320** | 240×320 |
| imgsz thực | 320 | 320 | **320** | **320** | 320 |
| data | ds_local | ds_local | ds_local | **ds_all** | ds_all |
| mosaic / mixup | 0.4 / 0.08 | 0.4 / 0.08 | 0.4 / 0.08 | **0.4 / 0.08** | 0.5 / 0.10 |
| close_mosaic | 25 | 25 | 25 | **25** | 40 |
| multi_scale | 0.0 | 0.0 | 0.0 | **0.0** | 0.25 |
| KD | không | không | không | **không** | không |
| s/epoch (đo từ `results.csv`) | 25,73 | 23,66 | 23,37 | **22,87** | — (huỷ @ep18) |

### Thời gian thực đo của toàn bộ chuỗi (từ cột `time` của `results.csv`)

| Run | Số ep | Tổng (s) | s/epoch | KD |
|---|---|---|---|---|
| `q_liteA` | 280 | 7.179,0 | 25,64 | ✅ |
| `q_liteE` | 280 | 12.750,7 | 45,54 | ✅ |
| `q_liteF` | 120 | 5.414,3 | 45,12 | ✅ |
| `q_liteG` | 120 | 4.121,4 | 34,35 | ✅ |
| `q_liteH` | 136 | 6.505,5 | 47,83 | ✅ |
| `q_liteI` | 200 | 5.146,4 | 25,73 | ❌ |
| `q_liteK` | 160 | 3.785,1 | 23,66 | ❌ |
| `q_liteM` | 160 | 3.738,6 | 23,37 | ❌ |
| **`q_liteN`** | **240** | **5.487,7** | **22,87** | ❌ |

Tổng thời gian GPU của riêng chuỗi lite ≈ **13,9 giờ**. Các run không KD nhanh hơn
rõ rệt (~23–26 s/ep so với ~34–48 s/ep), phù hợp với overhead forward teacher +
projector 430k params. `q_liteA` là ngoại lệ (25,64 s/ep dù có KD) — nhiều khả năng
do biến thể KD khác (`kd_aligned2` so với `DistillationModel` gốc) hoặc điều kiện
GPU lúc đó; không đủ dữ liệu để kết luận.

**Nhận xét:** từ liteK → liteM → liteN, **không có thay đổi kiến trúc hay augmentation
nào**. Chỉ có: thêm epoch, giảm lr, đổi seed, và (ở liteN) thêm 320 ảnh dữ liệu.
Đây là chiến lược "train lâu hơn trên nhiều dữ liệu hơn" — đúng đắn nhưng đã gần bão hoà:
mAP50 held-out chỉ nhích 0,9825 → 0,9829 (+0,0004) từ liteK sang liteM.