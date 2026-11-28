# SETUP — cài môi trường để chạy lại

Máy đã dùng: **Intel Arc B580 12,5 GB**, i5-14400F (16 luồng), 31,8 GB RAM, Windows.
PyTorch **2.9.1+xpu**, Ultralytics **8.4.198**, Python 3.12.16.

## 1. Cài từ đầu (khoảng 10 phút)

```powershell
cd F:\tele\edge-ai-challenge-2026-lan-2
New-Item -ItemType Directory -Force _env | Out-Null

# uv (1 file exe, quản lý python/pip rất nhanh)
curl.exe -sL -o _env\uv.zip https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip
Expand-Archive _env\uv.zip -DestinationPath _env\uv -Force
$uv = "F:\tele\edge-ai-challenge-2026-lan-2\_env\uv\uv.exe"

$env:UV_PYTHON_INSTALL_DIR = "F:\tele\edge-ai-challenge-2026-lan-2\_env\python"
$env:UV_CACHE_DIR          = "F:\tele\edge-ai-challenge-2026-lan-2\_env\cache"
& $uv python install 3.12
& $uv venv _env\venv --python 3.12
$py = "F:\tele\edge-ai-challenge-2026-lan-2\_env\venv\Scripts\python.exe"

# PyTorch cho Intel Arc: PHẢI dùng index-url xpu (wheel mặc định là CPU-only)
& $uv pip install --python $py torch==2.9.1+xpu torchvision==0.24.1+xpu `
      --index-url https://download.pytorch.org/whl/xpu
& $uv pip install --python $py ultralytics pandas scikit-learn pillow
```

Kiểm tra GPU:

```powershell
& $py -c "import torch; print(torch.__version__, torch.xpu.is_available(), torch.xpu.get_device_name(0))"
# 2.9.1+xpu True Intel(R) Arc(TM) B580 Graphics
```

Nếu `torch.xpu.is_available()` = False: cập nhật driver Intel Arc, hoặc thử
`torch==2.8.0+xpu` / `2.7.1+xpu`.

## 2. Biến môi trường cho mỗi phiên

Ultralytics/matplotlib mặc định ghi vào `C:\Users\<user>\AppData` (có thể bị chặn).
Trỏ về thư mục dự án:

```powershell
$env:YOLO_CONFIG_DIR = "F:\tele\edge-ai-challenge-2026-lan-2\work\ultralytics"
$env:MPLCONFIGDIR    = "F:\tele\edge-ai-challenge-2026-lan-2\work\mpl"
$env:PYTHONIOENCODING = "utf-8"      # để in tiếng Việt không lỗi
```

## 3. Trọng số pretrained

`03_train_det.py` cần file YOLO11 (`yolo11m.pt`). Nếu máy chưa có, chạy một lần:

```powershell
& $py -c "from ultralytics import YOLO; YOLO('yolo11m.pt')"    # tự tải về thư mục hiện tại
```

Hoặc tải thủ công từ `https://github.com/ultralytics/assets/releases` rồi trỏ
`--model <đường dẫn tới yolo11m.pt>`.

## 4. Kiểm tra nhanh mọi thứ đã đúng

```powershell
cd F:\tele\edge-ai-challenge-2026-lan-2\egde-ai-challenge-2026-lan-2-qualifiers
& $py QUALIFIER_SOLUTION\scripts\01_build_dataset.py      # in thống kê nhãn
& $py QUALIFIER_SOLUTION\scripts\04_eval_q.py --models QUALIFIER_SOLUTION\models\q_m320_best.pt `
      --imgsz 448 --tta 1 --clean 1 --per_class 0
# kỳ vọng: val: 320 images ... mAP50=0.9990  mAP50-95=0.9602
```

## 5. Ghi chú phần cứng

| Việc | Cấu hình | Tốc độ đo được |
|---|---|---|
| Train YOLO11m @320 | batch 24, 12 workers | 33,5 s/epoch (5.400 ảnh) |
| Train YOLO11s @320 | batch 32 | 17–21 s/epoch |
| Train YOLO11m @448 | batch 8 | ~120 s/epoch (không dùng) |
| Suy luận 4.000 ảnh @448 + TTA | batch mặc định | ~1,5 phút |
| Suy luận 1 ảnh @320 | – | 7,2 ms |

**Quy tắc:** theo dõi `GPU_mem` trong log; nếu gần 12 GB thì giảm `--batch`
(VRAM tràn → tốc độ giảm 3–15 lần do phải dùng bộ nhớ chia sẻ).
NMS đã được patch sang CPU trong `lib/xpu_patch.py` — không cần làm gì thêm.
