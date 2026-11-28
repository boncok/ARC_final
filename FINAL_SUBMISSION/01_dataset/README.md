# 01_dataset - toàn bộ dữ liệu huấn luyện

| Thư mục | Nội dung | Số ảnh | Nguồn |
|---|---|---|---|
| `ds_local/` | ảnh 7 lớp in-domain (phân hoạch lại từ dữ liệu BTC) | 5.680 | BTC cấp |
| `ds_all/` | phần còn lại của dữ liệu BTC | 320 | BTC cấp |
| `synth2/` | ảnh tổng hợp: nền ảnh web + vật crop từ ảnh in-domain | 3.000 | tự sinh (`synth2.py`) |
| `synth3/` | ảnh tổng hợp: nền in-domain đã inpaint box + vật crop sát biên | 4.000 | tự sinh (`synth3.py`) |
| `coco/` | COCO train2017, map 5 lớp (bottle/cup/phone/book/mouse) | 2.500 | COCO 2017 |
| `web/` | ảnh thật ngoài miền: 399 positive + 1.500 negative | 1.899 | Wikimedia Commons + ảnh nhóm chụp |
| `val_vc/` | 320 ảnh val in-domain có nhãn (+ `val_clean.txt`) | 320 | BTC cấp |
| `intent/` | `intent_train.csv`, `intent_test.csv`, `classes.txt`, `sample_submission.csv` | – | BTC cấp |

Nhãn YOLO nằm trong `<tên>/labels/<stem>.txt` (định dạng `cls cx cy w h` chuẩn hoá 0..1).

## Manifest huấn luyện

`train_da2.txt` - 21.399 dòng, đường dẫn **tương đối** so với thư mục này:

* `ds_local` 5.680 + `ds_all` 320 + `synth2` 3.000 + `synth3` 4.000×2 (lặp để cân bằng) +
  `web` 1.899 (399 pos + 1.500 neg) + `coco` 2.500 = **21.399** dòng, **17.399 ảnh unique**.
* Dựng lại bằng `python 02_training/detect/build_da2_list.py`.

## Cấu hình dataset

* `data_da2.yaml` - dùng cho bước 2/4/6 của chain (`path: __DATASET_ROOT__` được
  `run_chain.sh`/`train_detect.sh` thay bằng đường dẫn tuyệt đối của thư mục này; nếu chạy tay,
  hãy sửa dòng `path:` thành đường dẫn tuyệt đối của `01_dataset`).
* `data_ds_local.yaml` - chỉ tập in-domain (giai đoạn 1/3/5 của chain).

## Lưu ý

* Ảnh trong `val_vc` **không** có trong bất kỳ split train nào.
* Ảnh BTC cấp đã được resize về 320×240 (đúng input của model) để tiết kiệm dung lượng.
* Không có ảnh test ẩn và không có nhãn giả trên test.
