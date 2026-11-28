# 02 — Kiến trúc model và ngân sách 200.000 tham số

Model của v19 = `configs/yolo11_p2_liteB.yaml` (body) + `work/lite_head.py::DetectLite` (head).
Tổng **196.749 tham số**, còn dư **3.251** so với trần 200.000.

Con số này được xác nhận bởi **ba nguồn độc lập**:
1. `work/logs/q_liteN.log`: `[lite-trainer] total params=196749`
2. `export/out/verify_int16.json`: `"params_raw": 196749`
3. Phân rã giải tích từng lớp dưới đây (cộng lại đúng 196.749)

---

## 1. YAML body — `configs/yolo11_p2_liteB.yaml`

```yaml
nc: 7
depth_multiple: 1.0
width_multiple: 1.0
scales:
  n: [1.0, 1.0, 256]
```

`width_multiple = 1.0` nên **số kênh trong yaml là số kênh thật** (không bị co giãn).
Lưu ý: ultralytics vẫn `make_divisible(..., 8)` nên kênh 20 sẽ thành 24 — điều này
từng gây nhầm lẫn trong các sweep.

### Backbone (11 lớp, 4 lần downsample)

| # | Module | Kênh ra | Stride | Params |
|---|---|---|---|---|
| 0 | `Conv 3→24, k3, s2` | 24 | 2 | 696 |
| 1 | `Conv 24→24, k3, s2` | 24 | 4 | 5.232 |
| 2 | `C3k2 24, False, e=0.25` ×2 | 24 | 4 | 1.620 |
| 3 | `Conv 24→32, k3, s2` | 32 | 8 | 6.976 |
| 4 | `C3k2 32, False, e=0.25` ×2 | 32 | 8 | 2.832 |
| 5 | `Conv 32→40, k3, s2` | 40 | 16 | 11.600 |
| 6 | `C3k2 40, False, e=0.25` ×2 | 40 | 16 | 4.380 |
| 7 | `Conv 40→56, k3, s2` | 56 | 32 | 20.272 |
| 8 | `C3k2 56, True` ×2 | 56 | 32 | 27.328 |
| 9 | `SPPF 56, k5` | 56 | 32 | 8.008 |
| 10 | `C2PSA 56` ×2 | 56 | 32 | 18.760 |

**Backbone = 107.704 params.** Tầng stride-32 (7–10) chiếm **74.368 = 69% backbone**
dù **không hề được dùng để detect** — đây là món hời lớn nhất chưa khai thác (xem R4).

### Neck / head PAN (lớp 11–25)

| # | Module | Kênh ra | Stride | Params |
|---|---|---|---|---|
| 11 | `Upsample ×2` | 56 | 16 | 0 |
| 12 | `Concat[-1, 6]` | 96 | 16 | 0 |
| 13 | `C3k2 40, False` ×2 | 40 | 16 | 14.520 |
| 14 | `Upsample ×2` | 40 | 8 | 0 |
| 15 | `Concat[-1, 4]` | 72 | 8 | 0 |
| 16 | `C3k2 32, False` ×2 | 32 | 8 | 9.184 |
| 17 | `Upsample ×2` | 32 | 4 | 0 |
| 18 | `Concat[-1, 2]` | 56 | 4 | 0 |
| **19** | `C3k2 24, False` ×2 | **24** | **4 (P2)** | 5.256 |
| 20 | `Conv 24→24, k3, s2` | 24 | 8 | 5.232 |
| 21 | `Concat[-1, 16]` | 56 | 8 | 0 |
| **22** | `C3k2 32, False` ×2 | **32** | **8 (P3)** | 8.672 |
| 23 | `Conv 32→32, k3, s2` | 32 | 16 | 9.280 |
| 24 | `Concat[-1, 13]` | 72 | 16 | 0 |
| **25** | `C3k2 40, False` ×2 | **40** | **16 (P4)** | 13.560 |
| 26 | `Detect[19, 22, 25]` → `DetectLite` | — | [4,8,16] | **23.341** |

**Neck = 65.704 params.** Body (backbone + neck) = **173.408**.

### Điểm thiết kế đáng chú ý

- **Có P2 (stride 4)** — khác YOLO11 chuẩn (P3/P4/P5). Ở input 320×320, grid P2 là
  80×80 = 6.400 anchor, gấp 4 lần P3. Đây là lý do chính model bắt được vật nhỏ:
  phân tích lỗi trước đó cho thấy recall@IoU0.5 vùng 64–256 px² chỉ 0,9028 trong khi
  các vùng khác 0,969–0,997.
- **Bỏ P5 (stride 32) khỏi Detect** nhưng vẫn giữ backbone stride-32 (SPPF + C2PSA)
  để lấy ngữ cảnh toàn cục. Cái giá: 74.368 params cho tầng không sinh box.
- `C2PSA` (attention) ở cuối backbone: 18.760 params, đắt thứ nhì trong backbone.
- Tổng anchor @320×320: 80×80 + 40×40 + 20×20 = **8.400**.
  @256×320 (chế độ suy luận thực): 64×80 + 32×40 + 16×20 = **6.720**.

---

## 2. Head `DetectLite` — `work/lite_head.py:17`

```python
class DetectLite(Detect):
    def __init__(self, nc=80, reg_max=16, end2end=False, ch=(),
                 box_ch=32, cls_ch=64, box_dw=False):
```

Cấu hình dùng cho v19: `nc=7, reg_max=16, ch=(24,32,40), box_ch=24, cls_ch=40, box_dw=True`.

### Nhánh box `cv2` (khi `box_dw=True`)

```python
nn.Sequential(
    DWConv(x, x, 3),              # depthwise 3×3, giữ nguyên kênh
    Conv(x, box_ch, 1),           # pointwise mở rộng
    DWConv(box_ch, box_ch, 3),    # depthwise 3×3
    Conv(box_ch, box_ch, 1),      # pointwise
    nn.Conv2d(box_ch, 4*reg_max, 1),   # 64 kênh DFL
)
```

So với `Detect` chuẩn (`Conv(x,64,3) → Conv(64,64,3) → Conv2d(64,64,1)`), bản DW
thay 2 conv 3×3 dày bằng 2 cặp depthwise+pointwise ⇒ rẻ hơn ~4 lần mỗi kênh.

### Nhánh cls `cv3` (luôn depthwise, bất kể `box_dw`)

```python
nn.Sequential(
    nn.Sequential(DWConv(x, x, 3), Conv(x, cls_ch, 1)),
    nn.Sequential(DWConv(cls_ch, cls_ch, 3), Conv(cls_ch, cls_ch, 1)),
    nn.Conv2d(cls_ch, nc, 1),
)
```

### Phân rã tham số head (tính giải tích, đã đối chiếu)

Quy ước: `Conv(c1,c2,k)` trong ultralytics = `nn.Conv2d(bias=False)` + `BatchNorm2d`
⇒ params = `c1·c2·k²/g + 2·c2`. `DWConv(c,c,3)` ⇒ `9c + 2c = 11c`.
`nn.Conv2d` trần có bias.

**`cv2`** (box_ch=24, reg_max=16 → 64 kênh ra), mỗi mức x:

| Thành phần | Công thức | x=24 | x=32 | x=40 |
|---|---|---|---|---|
| `DWConv(x,x,3)` | 11x | 264 | 352 | 440 |
| `Conv(x,24,1)` | 24x + 48 | 624 | 816 | 1.008 |
| `DWConv(24,24,3)` | 264 | 264 | 264 | 264 |
| `Conv(24,24,1)` | 624 | 624 | 624 | 624 |
| `Conv2d(24,64,1)` | 1.600 | 1.600 | 1.600 | 1.600 |
| **Tổng/mức** | 35x + 2.536 | **3.376** | **3.656** | **3.936** |

`cv2` = **10.968**

**`cv3`** (cls_ch=40, nc=7), mỗi mức x:

| Thành phần | Công thức | x=24 | x=32 | x=40 |
|---|---|---|---|---|
| `DWConv(x,x,3)` | 11x | 264 | 352 | 440 |
| `Conv(x,40,1)` | 40x + 80 | 1.040 | 1.360 | 1.680 |
| `DWConv(40,40,3)` | 440 | 440 | 440 | 440 |
| `Conv(40,40,1)` | 1.680 | 1.680 | 1.680 | 1.680 |
| `Conv2d(40,7,1)` | 287 | 287 | 287 | 287 |
| **Tổng/mức** | 51x + 2.487 | **3.711** | **4.119** | **4.527** |

`cv3` = **12.357**

**`dfl`** = `DFL(reg_max=16)` chứa `nn.Conv2d(16,1,1,bias=False)` = **16** params
(không gradient — giải thích vì sao log ghi `359.253 parameters, 359.237 gradients`).

> **Head = 10.968 + 12.357 + 16 = 23.341** ✅ khớp đúng log `[lite-trainer] params=23341`.

### Đối chứng: head `Detect` chuẩn trên cùng body

`Detect.__init__` chọn `c2 = max(16, ch[0]//4, reg_max*4) = 64`,
`c3 = max(ch[0], min(nc,100)) = 24`:

| Nhánh | Công thức/mức | Tổng 3 mức |
|---|---|---|
| `cv2` = Conv(x,64,3)+Conv(64,64,3)+Conv2d(64,64,1) | 576x + 41.280 | **179.136** |
| `cv3` (DW, c3=24) | 35x + 1.111 | **6.693** |
| `dfl` | 16 | 16 |
| **Tổng** | | **185.845** |

⇒ Model dựng thẳng từ yaml không patch = 173.408 + 185.845 = **359.253 params**,
**khớp chính xác** dòng log `YOLO11_p2_liteB summary: 231 layers, 359,253 parameters`
trong cả `q_liteI.log` lẫn `q_liteN.log`.

**Đây là lý do phải patch head**: không patch thì vượt trần 1,8 lần.

> ⚠️ **Mâu thuẫn số liệu trong session (chưa giải thích được):** session báo
> `q_liteI` = **364.917** params / head **191.509** (session dòng 22033, 22415, đo từ
> checkpoint đã lưu), trong khi log train ghi **359.253**. Chênh **5.664**.
> Cả hai đều vượt xa trần 200.000 nên kết luận "liteI không hợp lệ" vẫn đúng,
> nhưng **không nên trích dẫn con số 364.917 như một sự thật đã kiểm chứng**.
> Số đáng tin cho v19 là 196.749 (ba nguồn độc lập kể trên).

---

## 3. Cơ chế patch head — hai đường, một bẫy

### Đường A: `patch_parse_model` (`work/lite_head.py:50`)

Bọc `ultralytics.nn.tasks.parse_model`: sau khi build xong, nếu `model[-1]` là
`Detect` mà không phải `DetectLite` thì thay bằng `DetectLite`, copy `i`, `f`, `stride`.
Cờ `tasks._lite_patched` chống patch trùng.

Dùng bởi `work/train_kd.py` khi `LITE=1` (các run liteA…liteH).
**Không gọi `bias_init()` ở đây** vì stride còn là zeros → `math domain error`;
`DetectionModel.__init__` sẽ gọi `bias_init()` sau khi tính stride.

### Đường B: `LiteDetectionTrainer` (`work/lite_trainer.py:21`)

Override `get_model()`: gọi `super().get_model()` (dựng lại từ yaml → head `Detect`
chuẩn), **sau đó** thay head và nạp lại weight head từ checkpoint:

```python
sd = net.float().state_dict()
head_keys = {k: v for k, v in sd.items() if k.startswith(f"model.{lite.i}.")}
missing, unexpected = lite.load_state_dict(head_keys, strict=False)
```

Có chốt chặn cứng ở dòng 47:

```python
p = sum(x.numel() for x in model.parameters())
assert p <= 200_000, p
```

Dùng bởi `work/train_lite2.py` khi `CUSTOM=1` (các run liteI…liteO).

### Bẫy đã gây hỏng `q_liteI`

`train_lite2.py` mặc định `CUSTOM=0`. Khi đó **không đường patch nào hoạt động**:
ultralytics dựng lại model từ `self.model.yaml` (ghi `Detect`), rồi nạp state_dict
của checkpoint liteH (head `DetectLite`) bằng `intersect_dicts` ⇒ chỉ khớp phần body.

Log liteI: `Transferred 595/631 items` — **36 key head bị bỏ**, head học lại từ random.
Kết quả: model 359.253 params (không hợp lệ) nhưng body rất tốt.

Log liteK/M/N sau khi sửa: `restored=157 missing=133 unexpected=157` — head lite được
khởi tạo lại **có chủ đích** (vì head nguồn là `Detect` chuẩn, không tương thích),
body giữ nguyên. `assert` bảo đảm không vượt trần.

**Bài học thiết kế:** đặt tên class custom trong yaml là chưa đủ — ultralytics luôn
rebuild từ yaml, nên mọi đường train đều phải patch tường minh. Việc thiếu một biến
env (`CUSTOM=1`) đã làm mất một run 200 epoch (~2 giờ GPU).

---

## 4. Ngân sách còn lại và các phương án đã đo

`work/param_cls.py` (chạy thật trong session, dựng model từ yaml rồi thay head):

| `cls_ch` | head params | tổng params | trạng thái |
|---|---|---|---|
| 32 | — | 193.725 | dư 6.275 |
| **40** | **23.341** | **196.749** | **đang dùng — dư 3.251** |
| 44 | 24.997 | 198.405 | dư 1.595 |
| 45 | 25.426 | 198.834 | dư 1.166 |
| 46 | 25.861 | 199.269 | dư 731 |
| 47 | 26.302 | 199.710 | dư 290 (liteO đã thử, bị huỷ) |
| 48 | 26.749 | 200.157 | ❌ vượt 157 |

Mỗi +1 kênh cls tốn **~435 params** (3 mức × (x + 2·cls_ch + 2 + nc + 11) ≈ 435).

Các cấu hình khác đã sweep (`work/sweep_lite*.py`, `work/param_calc.py`):

| Cấu hình | Tổng params | Ghi chú |
|---|---|---|
| liteA: (16,32,40,48) box24/cls48/plain | 198.913 | head 54.957, body 143.956 |
| liteB: (24,32,40,56) box24/cls40/dw | **196.749** | head 23.341, body 173.408 |
| (16,32,48,56) box16/cls32/dw | 197.797 | body 181.104, head 16.693 |
| (24,32,40,56) box20/cls40/dw | 194.889 | |
| (24,32,40,56) box16/cls32/dw | 190.101 | |
| (20,32,40,56) box16/cls32/plain | 206.949 | ❌ |
| (24,40,48,64) box16/cls32/plain | 271.693 | ❌ |

### Bằng chứng "nút thắt là head"

Cùng một body 173.408 params:

| Head | Params head | clean-val mAP50 |
|---|---|---|
| `Detect` chuẩn (liteI, không hợp lệ) | 185.845 | **0,9843** |
| `DetectLite` box24/cls40/dw (liteK) | 23.341 | 0,9825 |

Chênh **0,0018** cho ~162k params head. Đây là cơ sở của giả thuyết liteO
(cls 47, head 26.302, tổng 199.710) — **chưa được kiểm chứng** vì run bị huỷ ở ep18.

Cần thận trọng: liteI và liteK khác nhau cả về **số epoch đã train head**
(head liteI học 200 ep từ random, head liteK học 160 ep) nên 0,0018 không thuần túy
là hiệu ứng dung lượng. Xem phản biện trong [06](06_phan_tich_phan_bien.md).

---

## 5. Buffers và tham số sau fusion

| Đại lượng | Giá trị | Nguồn |
|---|---|---|
| Params thô (có BN) | **196.749** | log lite-trainer, `verify_int16.json` |
| Params sau fusion BN | **194.021** | `export/out/export_meta.json`, `verify_int16.json` |
| Buffers (anchors/strides/BN running stats) | ~5.565 | session block 16437 |
| GFLOPs @320 | 5,4 (chưa fuse) / 2,1 (liteA) | log model summary |
| Số lớp | 231 (thô) / 129 (fused) | log model summary |

**Rủi ro hợp lệ:** đề ghi "Tối đa 200.000 tham số" nhưng không định nghĩa rõ đếm
trước hay sau fusion, có tính buffer không. Cả 196.749 và 194.021 đều dưới trần nên
an toàn trong mọi cách hiểu. Nếu nâng lên cls 47 (199.710) thì **cách đếm có tính
buffer sẽ vượt trần** — cần làm rõ với ban tổ chức trước khi theo hướng đó.