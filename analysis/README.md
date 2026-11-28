# analysis/ — script phân tích & thí nghiệm (bản gốc)

Đây là **toàn bộ script phân tích đã dùng trong quá trình làm**, giữ nguyên như lúc
chạy để có thể đối chiếu từng con số trong `../README.md` và `../results/eval.md`.
Chúng **không phải** pipeline chính thức — pipeline tái lập được nằm ở `../solution/scripts/`.

## Lưu ý quan trọng

Các script trong thư mục này **còn hard-code đường dẫn workspace cũ**, ví dụ:

```python
ROOT = Path(r"F:\tele\edge-ai-challenge-2026-lan-2")
Q    = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers"
SOL  = Q / "QUALIFIER_SOLUTION"
```

Muốn chạy lại chúng, sửa `ROOT` ở đầu file trỏ về thư mục chứa package này, và trỏ
`Q`/`SOL` về `FINAL_VONG_LOAI/data` và `FINAL_VONG_LOAI/solution`. Nhiều script còn
đọc cache dự đoán (`predcache_*.npz`) đã sinh từ trước — các cache đó **không** nằm
trong package (trừ `work/predcache_test_final.npz`), nên script sẽ tính lại (chậm hơn).

## Danh mục

| Script | Việc nó làm | Kết quả đáng chú ý |
|---|---|---|
| `eval_q.py`, `eval_rect.py` | đo mAP50/mAP50-95, hỗ trợ ảnh chữ nhật `[cao,rộng]` | `eval_rect` phát hiện 320×320 và 256×320 cho kết quả y hệt |
| `sweep_kd2.py` | sweep conf / NMS IoU / max_det trên cache | chốt conf 0,0005 · IoU 0,65 · max_det 100 |
| `sweep_q.py` | sweep conf cho model lớn | conf 0,001–0,1 đều 0,9990 |
| `perclass_postproc.py`, `perclass_det.py`, `postproc_holdout.py` | tối ưu hậu xử lý theo từng lớp + kiểm định chia đôi | per-class **thua** global (Δ = −0,0005) ⇒ loại |
| `boxdilate.py` | nới/thu biên box sau NMS | 0,96 → +0,0003 = nhiễu |
| `softnms_test.py`, `softnms2.py` | soft-NMS gaussian | giảm ~0,025 ⇒ loại |
| `soup.py` | trung bình `state_dict` nhiều checkpoint | **soup q_kd2 + q_kd3 = 0,9326** ← bản nộp |
| `holdout_soup.py` | kiểm định soup trên 2 nửa val sạch | soup thắng cả 2 nửa ⇒ cải thiện thật |
| `build_sub.py`, `build_sub_global.py`, `build_sub_perclass.py` | dựng submission các cấu hình | global → `submission_kd_v5/v6` |
| `intent_q.py`, `intent_oov.py`, `intent_ensemble_balance.py` | intent TF-IDF/rule OOV/Sinkhorn | OOV sửa 148 câu; Sinkhorn không đổi nhãn |
| `textcnn_intent.py` | TextCNN thuần PyTorch | val accuracy 1,0000, 41.429 params |
| `arch_search.py` | quét params các kiến trúc ≤200k | tìm ra 199.253 và các phương án P2 |
| `p2/*.py` | dựng yaml P2–P4, đếm params, transfer trọng số | forward 240×320 chạy được nhưng không transfer sạch ⇒ loại |

`p2/` gồm: `make_p2.py` (P2–P5), `make_p2b.py` (P2–P4 cắt P5, forward 240×320 OK),
`search_match.py` (đếm tensor khớp shape), `transfer_p2.py`, `transfer_p2b.py` (greedy —
sai), `transfer_p2c.py` (ánh xạ ngữ nghĩa, 943/1033 tensor).
