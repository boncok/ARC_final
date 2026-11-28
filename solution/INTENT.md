# INTENT — phân tích text và mô hình phân loại ý định

## 1. Dữ liệu

| | Số câu | Ghi chú |
|---|---|---|
| Train | 6.000 | **cân bằng 1.200/lớp** |
| Test | 4.000 | dự đoán nhãn cho từng `question_id` |

5 nhãn: `COUNT · EXIST · LIST · LOCATION · OUT_OF_SCOPE`.

Câu hỏi tiếng Việt **không dấu**, sinh theo khuôn mẫu nhưng có nhiều cách diễn đạt
("Ban oi, …", "Cho minh hoi, …", "Xin hoi, …"). Ví dụ:

```
COUNT     Co duoc bao nhieu chai nuoc trong anh?
EXIST     Xin hoi, trong hinh nay co coc uong nuoc khong?
LIST      Trong buc anh nay xuat hien bao nhieu nhom vat the?
LOCATION  Vi tri thung giay so voi khung hinh la trai, giua hay phai?
OUT_OF_SCOPE  Cho toi hoi, coc nay dung de uong ca phe hay tra nhi?
```

## 2. Tiền xử lý text (`norm`)

1. Chuyển chữ thường.
2. Bỏ dấu tiếng Việt (NFD → loại bỏ dấu kết hợp, `đ` → `d`).
3. Thay mọi ký tự không phải chữ/số bằng dấu cách, gộp khoảng trắng.

Không stemming/stopword: dữ liệu đủ lớn (6.000 câu) nên để mô hình tự học.

## 3. Đặc trưng

**TF-IDF ghép hai không gian** (mỗi cái `min_df=2`, `sublinear_tf=True`):

| Thành phần | N-gram | Bắt được gì |
|---|---|---|
| Word | 1–2 | từ khoá: "bao nhieu", "vi tri", "khong", "loai doi tuong" |
| Char (`char_wb`) | 2–5 | biến thể chính tả/ghép từ, đuôi câu, dấu câu đã bỏ |

Ghép word + char quan trọng vì câu hỏi có nhiều biến thể viết liền/rời.

## 4. So sánh mô hình (5-fold CV, 6.000 câu)

| Mô hình | Accuracy |
|---|---|
| LogisticRegression C=5 | 0,9992 |
| **LogisticRegression C=20** | **0,9998** |
| LinearSVC C=1 | 0,9998 |
| LinearSVC + calibration | 0,9997 |
| ComplementNB | 0,9952 |
| Luật từ khoá thuần (72,1% coverage) | 0,8442 (trong số câu khớp luật) |

⇒ Chọn **LogisticRegression C=20** (đơn giản, xác suất hiệu chuẩn tốt, không cần GPU).
Mô hình học gần như hoàn hảo phần *hình thức* câu hỏi.

## 5. Vấn đề còn lại: vật thể NGOÀI 7 lớp (OOV)

### 5.1 Quy ước của đề (phát hiện quan trọng)

Khảo sát 1.014 câu hỏi dạng "vị trí" trong train:

| Nhãn | Số câu | Có chứa tên 1 trong 7 lớp? |
|---|---|---|
| LOCATION | 911 | 90,1% |
| **OUT_OF_SCOPE** | 103 | **0%** ← toàn bộ là vật thể lạ |

Ví dụ OOS dạng vị trí: "Binh hoa nam o dau trong anh?", "Cai remote nam o dau trong canh?",
"May tinh bang nam o dau trong khung hinh?".

⇒ **Quy ước: câu hỏi về vật thể không thuộc 7 lớp là OUT_OF_SCOPE, bất kể mẫu câu**
("ở đâu", "bao nhiêu", "có … không"). TF-IDF **không thể** tổng quát hoá sang tên vật thể
chưa từng xuất hiện trong train — đây chính là lỗ hổng làm sai điểm.

### 5.2 Lớp luật OOV

```
B1. Từ điển 7 lớp + đồng nghĩa:
    bottle:  chai, chai nuoc, chai nhua, binh nuoc, binh
    cup:     coc, ly, tach, coc uong, ly nuoc
    phone:   dien thoai, smartphone, dien thoai di dong
    book:    sach, cuon sach, quyen sach, sach vo
    mouse:   chuot, chuot may tinh, con chuot
    box:     hop, thung, thung giay, hop giay, hop carton, hop cac tong
    toy_car: xe do choi, oto do choi, o to do choi, xe hoi do choi, xe
B2. Nếu câu chứa thuật ngữ thuộc từ điển       → giữ nhãn của mô hình.
B3. Nếu không chứa, nhưng câu có "khung" nhắc tới vật thể
    ("co X khong", "bao nhieu X", "vi tri cua X", "X nam o …", "dem so X")
    và X không thuộc từ điển                     → gán OUT_OF_SCOPE.
B4. Không áp dụng cho LIST (câu hỏi về "loại/nhóm", không có vật thể cụ thể).
```

### 5.3 Kiểm chứng: giữ riêng 6 tên vật thể khỏi train

Mô phỏng đúng tình huống "test có vật thể chưa thấy": ẩn 6 tên (bình hoa, mũ, chim,
đèn bàn, đồng xu, máy tính bảng) khỏi tập train, để 89 câu làm test:

| | Accuracy trên 89 câu |
|---|---|
| chỉ mô hình | 0,6517 |
| **+ luật OOV** | **0,8764** |

### 5.4 Tác dụng trên test

| | COUNT | EXIST | LIST | LOCATION | OUT_OF_SCOPE |
|---|---|---|---|---|---|
| chỉ mô hình | 800 | 801 | 800 | **875** | **724** |
| **+ luật OOV** | 800 | 800 | 800 | **802** | **798** |

- 4.000 câu ÷ 5 lớp = **800/lớp** ⇒ phân bố sau khi sửa gần như hoàn hảo.
- Luật sửa **74 câu**; rà tay 100% là vật thể ngoài 7 lớp: laptop, mũ, bút, chim, đồng hồ,
  tai nghe, đồng xu, quạt, nến, kính mắt, ổ cắm, remote, đĩa, thước kẻ, máy tính bảng,
  chậu cây, ví, giày, kẹo, chó, mèo, người, em bé, chuối, táo, bánh mì, thìa, ghế,
  chia khoá, giấy vệ sinh, bát, bóng…
- **Trên train, luật không sửa câu nào** (0 false positive) vì mọi câu train đều chứa
  vật thể đã biết hoặc thuộc dạng LIST.

## 6. File và cách chạy

```powershell
& $py QUALIFIER_SOLUTION\scripts\06_intent_q.py     # CV 5 mô hình + xuất dự đoán mô hình thuần
& $py QUALIFIER_SOLUTION\scripts\07_intent_oov.py   # thêm luật OOV -> results/intent_test_predictions.csv
```

`results/intent_test_predictions.csv` có 3 cột: `question_id, intent (đã áp luật), intent_model
(dự đoán thô)`. `08_build_sub.py` dùng cột `intent`.

## 7. Nếu muốn nâng tiếp

- Mô hình đã 0,9998 CV; phần còn sai là do **từ vựng vật thể** chứ không phải ngữ pháp.
  Cách tốt nhất là bổ sung từ điển đồng nghĩa (ví dụ "quyển truyện" → book) nếu BTC dùng.
- Có thể thay bằng **PhoBERT/TextCNN** (đề gợi ý TextCNN cho triển khai), nhưng với dữ liệu
  này lợi ích gần như bằng 0 và khó đạt 0,9998.
