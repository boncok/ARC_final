# -*- coding: utf-8 -*-
"""BƯỚC 00: sửa `path:` trong dataset/data.yaml cho đúng vị trí thực của package.

Ultralytics resolve đường dẫn dataset **tương đối theo thư mục làm việc hiện tại**
(không phải theo file yaml), nên nếu bạn copy package sang chỗ khác thì phải chạy
script này một lần. Script tự lấy đường dẫn tuyệt đối của `solution/dataset`.

Chạy:  python solution/scripts/00_fix_dataset_path.py
"""
import sys
from pathlib import Path

SOL = Path(__file__).resolve().parents[1]
DS = SOL / "dataset"
YAML = DS / "data.yaml"


def main():
    if not YAML.exists():
        sys.exit(f"không thấy {YAML}\nChạy 01_build_dataset.py trước để tạo dataset.")
    lines = YAML.read_text(encoding="utf-8").splitlines()
    out, done = [], False
    for ln in lines:
        if ln.startswith("path:"):
            out.append(f"path: {DS.as_posix()}")
            done = True
        else:
            out.append(ln)
    if not done:
        out.insert(0, f"path: {DS.as_posix()}")
    YAML.write_text("\n".join(out) + "\n", encoding="utf-8")

    # kiểm tra ảnh tồn tại
    for sp in ("train", "val"):
        d = DS / "images" / sp
        n = len(list(d.glob("*"))) if d.exists() else 0
        print(f"  {sp:5s}: {n} ảnh  ({d})")
    print(f"đã ghi path = {DS.as_posix()}  →  {YAML}")


if __name__ == "__main__":
    main()
