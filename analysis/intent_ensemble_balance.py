"""Intent: ensemble + Sinkhorn balancing (dùng prior "test cân bằng 800/lớp").

Bằng chứng cân bằng: sau luật OOV, TF-IDF cho 800/800/800/802/798 — gần đúng 1/5 của 4.000.
Ở đây ta:
  1. Lấy xác suất từ 2 mô hình (TF-IDF LogReg và TextCNN) rồi trung bình (ensemble).
  2. Áp luật OOV như mask cứng (câu hỏi về vật thể ngoài 7 lớp -> OOS xác suất 1).
  3. Sinkhorn scaling để mỗi lớp có đúng 800 câu, tối thiểu hoá -log p.
Kiểm chứng trên 600 câu hold-out (cũng cân bằng 120/lớp) trước khi áp lên test.
"""
import csv, importlib.util, json
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\tele\edge-ai-challenge-2026-lan-2")
Q = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers"
WORK = ROOT / "qual_work"
INTENTS = ["COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"]

spec = importlib.util.spec_from_file_location("io", WORK / "intent_oov.py")
io = importlib.util.module_from_spec(spec); spec.loader.exec_module(io)


def sinkhorn_balance(prob, target_counts, iters=200):
    """Scale columns so column sums match target_counts; returns adjusted probabilities."""
    p = prob.copy()
    target = np.asarray(target_counts, dtype=np.float64)
    for _ in range(iters):
        col = p.sum(0)
        p *= (target / np.clip(col, 1e-9, None))[None, :]
        row = p.sum(1, keepdims=True)
        p /= np.clip(row, 1e-12, None)
    return p


def main():
    # ---------- dữ liệu ----------
    tr = list(csv.DictReader(open(Q / "intent_train.csv", encoding="utf-8")))
    te = list(csv.DictReader(open(Q / "intent_test.csv", encoding="utf-8")))
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(tr))
    val_rows = [tr[i] for i in idx[:600]]
    trn_rows = [tr[i] for i in idx[600:]]

    Xtr = [io.iq.norm(r["question"]) for r in trn_rows]
    ytr = np.array([r["intent"] for r in trn_rows])
    Xva = [io.iq.norm(r["question"]) for r in val_rows]
    yva = np.array([r["intent"] for r in val_rows])

    # TF-IDF model
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    clf = make_pipeline(io.iq.word_char_union(), LogisticRegression(max_iter=3000, C=20))
    clf.fit(Xtr, ytr)
    classes = list(clf.classes_)
    P_va_tfidf = clf.predict_proba(Xva)

    # TextCNN model (đã train sẵn trong qual_work/results_textcnn)
    import torch
    import torch.nn as nn
    ck = torch.load(WORK / "results_textcnn/textcnn.pt", weights_only=False)
    vocab = ck["vocab"]
    MAX_LEN, EMB, NF = 32, 48, 64

    class TextCNN(nn.Module):
        def __init__(self, v, n=5, emb=EMB, nf=NF, ks=(2, 3, 4), drop=0.3):
            super().__init__()
            self.emb = nn.Embedding(v, emb, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(emb, nf, k, padding=k // 2) for k in ks])
            self.drop = nn.Dropout(drop)
            self.fc = nn.Linear(nf * len(ks), n)
        def forward(self, x):
            e = self.emb(x).transpose(1, 2)
            h = [torch.relu(c(e)).max(dim=2).values for c in self.convs]
            return self.fc(self.drop(torch.cat(h, dim=1)))

    tcnn = TextCNN(len(vocab)); tcnn.load_state_dict(ck["state"]); tcnn.eval()

    def tcnn_probs(questions):
        ids = []
        for q in questions:
            t = io.iq.norm(q).split()[:MAX_LEN]
            i = [vocab.get(w, 1) for w in t] + [0] * (MAX_LEN - len(t))
            ids.append(i)
        with torch.no_grad():
            logits = tcnn(torch.tensor(ids))
            p = torch.softmax(logits, 1).numpy()
        # TextCNN huấn luyện với INTENTS theo thứ tự chuẩn
        return p

    P_va_cnn = tcnn_probs([r["question"] for r in val_rows])

    def acc(p, y):
        pred = [INTENTS[i] for i in p.argmax(1)]
        return np.mean([a == b for a, b in zip(pred, y)])

    print(f"val 600 câu (120/lớp)")
    print(f"  TF-IDF           acc = {acc(P_va_tfidf, yva):.4f}")
    print(f"  TextCNN          acc = {acc(P_va_cnn, yva):.4f}")
    ens = 0.5 * P_va_tfidf + 0.5 * P_va_cnn
    print(f"  ensemble 50/50   acc = {acc(ens, yva):.4f}")

    # rule mask (hard) trên val
    for name, P in (("TF-IDF", P_va_tfidf), ("ensemble", ens)):
        Pm = P.copy()
        n_rule = 0
        for i, r in enumerate(val_rows):
            new = io.rule_oov(Xva[i], INTENTS[int(P[i].argmax())])
            if new == "OUT_OF_SCOPE":
                k = INTENTS.index("OUT_OF_SCOPE")
                if Pm[i].argmax() != k:
                    n_rule += 1
                Pm[i] = 0.0; Pm[i, k] = 1.0
        acc_rule = acc(Pm, yva)
        # Sinkhorn
        counts = np.bincount([INTENTS.index(v) for v in yva], minlength=5)
        Ps = sinkhorn_balance(Pm, counts)
        print(f"  {name:9s} + rule: {acc_rule:.4f} (rule áp {n_rule} câu)  + Sinkhorn: {acc(Ps, yva):.4f}")

    # ---------- áp lên test ----------
    Xte = [io.iq.norm(r["question"]) for r in te]
    P_te_tfidf = clf.predict_proba(Xte)
    P_te_cnn = tcnn_probs([r["question"] for r in te])
    P_te = 0.5 * P_te_tfidf + 0.5 * P_te_cnn
    n_rule = 0
    for i, q in enumerate(Xte):
        if io.rule_oov(q, INTENTS[int(P_te[i].argmax())]) == "OUT_OF_SCOPE":
            k = INTENTS.index("OUT_OF_SCOPE")
            if P_te[i].argmax() != k:
                n_rule += 1
            P_te[i] = 0.0; P_te[i, k] = 1.0
    raw = [INTENTS[i] for i in P_te.argmax(1)]
    P_bal = sinkhorn_balance(P_te, [800] * 5)
    bal = [INTENTS[i] for i in P_bal.argmax(1)]
    from collections import Counter
    print(f"\ntest: rule áp {n_rule} câu | trước Sinkhorn: {dict(Counter(raw))}")
    print(f"      sau Sinkhorn : {dict(Counter(bal))} | đổi nhãn: {sum(a!=b for a,b in zip(raw,bal))}")

    out = WORK / "intent_test_predictions_final.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["question_id", "intent", "intent_before_balance"])
        for r, a, b in zip(te, bal, raw):
            w.writerow([r["question_id"], a, b])
    print("saved", out)


if __name__ == "__main__":
    main()
