# MANIFEST — file quan trọng + SHA-256

Sinh ngày 2026-11-09, mốc dừng theo yêu cầu. Dùng để kiểm tra package không bị sửa.

## Bản nộp

| File | SHA-256 | Ghi chú |
|---|---|---|
| `submission/submission_FINAL.csv` | `84208b07ae305342411f6b8464e60cf78f9d8e79801eef9927d1a37de1e42bfc` | **BẢN NỘP** 8.000 dòng |
| `submission/submission_rebuild.csv` | (giống hệt từng byte file trên) | kết quả tái lập |
| `submission/submission_kd_v5.csv` | – | bản trước: q_kd3 đơn, 0,9285 |
| `submission/submission_kd_v3.csv` | – | bản trước: không hậu xử lý thêm |

## Model

| File | Params | SHA-256 |
|---|---|---|
| `models/soup_kd3_c_FINAL.pt` | 199.253 | `c8ebc87adf52769ada244f7c47c8688b74627d34ba71d0089ef0b7ad016504c5` |
| `models/q_kd3_last.pt` | 199.253 | `c2575bdb9f3101394ff8da8d8f800ff835f7d80f4140b2432ed3ec87a9d8e98a` |
| `models/q_kd2_best.pt` | 199.253 | `0861f59905bdb4578484da936960266a8e8c7079d095b332991a9f89003f2411` |
| `models/q_kd1_best.pt` | 199.253 | `a792da43eb2f474ab8b61789af9a62f155495ff583290e1999512f6da0e19a12` |
| `models/q_tiny_best.pt` | 146.001 | `021d62d95d8450a3ac90fe61771b80d95b87b794f57d944535780ef145ab21c4` |
| `models/teacher_q_m320_best.pt` | 20.058.405 | `ec7d38d4154af012509991f0023c82ae107d6b2478c8fd0e95c3fba1cdd4a21c` |
| `models/textcnn_intent.pt` | 41.429 | `a328b0fdf0ea6b8e887f1709bfff810f668857322bbc72d1943ae11fe7bc9915` |

## Dữ liệu phụ trợ

| File | SHA-256 |
|---|---|
| `results/intent_test_predictions.csv` | `0d934f1f955ba112c0666d67f2f559e7632081d8f8f952e117dc7e2b1329ca6e` |

`results/intent_test_predictions.csv` phải đúng hash này, nếu không
`09_build_sub_final.py` sẽ ra 8 dòng INTENT khác bản nộp (bản Sinkhorn có phân bố
800/794/800/804/802 — **không dùng**).

## Kiểm tra nhanh

```bash
sha256sum submission/submission_FINAL.csv
# phải in ra 84208b07...
```
