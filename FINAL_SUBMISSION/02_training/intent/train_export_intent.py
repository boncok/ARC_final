# -*- coding: utf-8 -*-
"""Chung ket: train Intent TextCNN lon hon (<=200K params) va export int8 TFLite
dung dinh dang repo baseline (C array textcnn_model.cc + vocab.cc giu nguyen).

Rang buoc BTC: moi model <=200K, tong Detect+Intent <=400K.
Detect giu 197.433 -> Intent toi da 202.567 (tran 200.000).

Tokenizer PHAI khop firmware logic.c:
  normalize_text: lowercase, giu [a-z0-9_], moi ky tu khac -> ' '
  tokenize: tach theo ' ', id = chi_so_trong_vocab + 2, OOV = 1, pad = 0, SEQ_LEN = 32
Vocab lay NGUYEN VAN tu firmware/baseline/main/models/vocab.cc (261 tu).
Run: _env/tfvenv/Scripts/python.exe export/intent_final/train_export_intent.py
"""
import os
import csv
import json
import re
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(os.environ.get("PKG_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "01_dataset/intent"
FW = ROOT / "03_firmware/esp32s3_infer/main"
OUT = ROOT / "02_training/intent/repro"  # khong ghi de ban dang nap firmware
OUT.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 32
PAD, UNK = 0, 1
INTENTS = ["COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"]  # logic.c INTENT_NAMES
DET_PARAMS = 197_433
E, C = 96, 192  # embedding dim, conv filters

# ---- vocab nguyen van tu vocab.cc ----
vocab_src = (FW / "models/vocab.cc").read_text(encoding="utf-8")
words = re.findall(r'"([^"]*)"', vocab_src.split("vocab[]", 1)[1])
V0 = len(words)
V = V0 + 2
print(f"vocab {V0} tu -> Embedding {V} (id 0=pad 1=unk, +2)")

# ---- normalize y het firmware ----
def norm(s: str) -> str:
    s = str(s).lower()
    s = "".join(c if (("a" <= c <= "z") or ("0" <= c <= "9") or c == "_") else " " for c in s)
    return re.sub(r"\s+", " ", s).strip()

W2I = {w: i + 2 for i, w in enumerate(words)}

def enc(q: str) -> list:
    ids = [W2I.get(t, UNK) for t in norm(q).split()]
    ids = ids[:SEQ_LEN]
    return ids + [PAD] * (SEQ_LEN - len(ids))

rows = list(csv.DictReader(open(DATA / "intent_train.csv", encoding="utf-8")))
X = np.array([enc(r["question"]) for r in rows], dtype=np.int32)
y = np.array([INTENTS.index(r["intent"]) for r in rows], dtype=np.int32)
print(f"train {len(X)} cau | dist { {INTENTS[i]: int((y==i).sum()) for i in range(5)} }")
print("sample:", norm(rows[0]["question"]))

# ---- split stratify 90/10 co dinh ----
rng = np.random.default_rng(0)
tr_idx, va_idx = [], []
for c in range(5):
    idx = np.where(y == c)[0]
    rng.shuffle(idx)
    k = int(len(idx) * 0.1)
    va_idx += list(idx[:k]); tr_idx += list(idx[k:])
tr_idx = np.array(tr_idx); va_idx = np.array(va_idx)
Xtr, ytr, Xva, yva = X[tr_idx], y[tr_idx], X[va_idx], y[va_idx]
print(f"split train {len(Xtr)} / val {len(Xva)}")

class GatherEmb(tf.keras.layers.Layer):
    """Embedding = tf.gather thuan (tranh Less/Select do keras Embedding chen vao)."""

    def __init__(self, V, E, **kw):
        super().__init__(**kw)
        self.V, self.E = V, E

    def build(self, input_shape):
        self.emb = self.add_weight(name="emb", shape=(self.V, self.E),
                                   initializer="uniform", trainable=True)

    def call(self, ids):
        return tf.gather(self.emb, ids, axis=0)


tf.random.set_seed(0)
# Dung CHI cac op da dang ky trong resolver hien tai (tranh EXPAND_DIMS/SELECT_V2):
# Embedding=GATHER, Reshape=RESHAPE, Conv1D->Conv2D kernel (1,3)=CONV_2D,
# GlobalMaxPool->ReduceMax=REDUCE_MAX, Dense=FULLY_CONNECTED, Softmax=SOFTMAX.
inp = tf.keras.Input(shape=(SEQ_LEN,), dtype=tf.int32, name="ids")
z = GatherEmb(V, E, name="emb")(inp)                                    # (None,32,E) = GATHER
z = tf.keras.layers.Reshape((1, SEQ_LEN, E), name="r1")(z)              # (None,1,32,E)
z = tf.keras.layers.Conv2D(C, (1, 3), padding="same", activation="relu", name="c1")(z)
z = tf.keras.layers.Conv2D(C, (1, 3), padding="same", activation="relu", name="c2")(z)
z = tf.keras.layers.MaxPooling2D(pool_size=(1, SEQ_LEN), name="gmp")(z)  # (None,1,1,C) = global max
z = tf.keras.layers.Flatten(name="r2")(z)                              # (None,C)
out = tf.keras.layers.Dense(5, activation="softmax", name="logits")(z)
km = tf.keras.Model(inp, out)
params = int(km.count_params())
print(f"intent params {params} | tong voi detect {DET_PARAMS + params} (<=400000)")
assert params <= 200_000, params
assert DET_PARAMS + params <= 400_000

km.compile(optimizer=tf.keras.optimizers.Adam(2e-3),
           loss="sparse_categorical_crossentropy", metrics=["accuracy"])
cb = [tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6,
                                      restore_best_weights=True)]
km.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=40, batch_size=128,
       callbacks=cb, verbose=2)
acc_keras = float(km.evaluate(Xva, yva, verbose=0)[1])

# ---- int8 TFLite (input int32 ids, output int8) ----
def rep():
    for i in range(len(X)):
        yield [X[i:i + 1]]

# Model hoa batch=1 (dung lai layer da train -> cung trong so) de shape tinh,
# tranh op dong (SHAPE/PACK) va chi dung op da dang ky trong resolver.
inp1 = tf.keras.Input(shape=(SEQ_LEN,), batch_size=1, dtype=tf.int32, name="ids")
x = inp1
for layer in km.layers[1:]:
    x = layer(x)
km1 = tf.keras.Model(inp1, x)

conv = tf.lite.TFLiteConverter.from_keras_model(km1)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
# Khong dat inference_input_type: input la token id int32 (chi so cua Gather),
# converter giu nguyen int32; chi ep output int8 (infer.cc dequant int8).
conv.inference_output_type = tf.int8
conv.representative_dataset = rep
tflite = conv.convert()
(OUT / "textcnn_int8.tflite").write_bytes(tflite)
print(f"tflite {len(tflite)} B")

it = tf.lite.Interpreter(model_content=tflite)
it.allocate_tensors()
ind = it.get_input_details()[0]
outd = it.get_output_details()[0]
print("input", ind["dtype"], ind["shape"], "| output", outd["dtype"], outd["quantization"])

def infer1(ids):
    it.set_tensor(ind["index"], ids[None].astype(ind["dtype"]))
    it.invoke()
    o = it.get_tensor(outd["index"])[0].astype(np.int32)
    if outd["dtype"] == np.int8:
        s, zp = outd["quantization"]
        return (o - zp) * s
    return o

pred = np.array([int(np.argmax(infer1(Xva[i]))) for i in range(len(Xva))])
acc_tfl = float((pred == yva).mean())
print(f"acc keras {acc_keras:.4f} | tflite int8 {acc_tfl:.4f} on val {len(Xva)}")

# ops used (de firmware biet resolver)
try:
    ops = sorted({d["op_name"] for d in it._get_ops_details()})
    print("ops:", ops)
except Exception as ex:
    print("ops unknown", ex)

# ---- C array dung dinh dang repo ----
lines = []
for i in range(0, len(tflite), 16):
    lines.append("  " + ", ".join(f"0x{b:02x}" for b in tflite[i:i + 16]) + ",")
cc = f'#include "textcnn_model.h"\n// AUTO-GENERATED from textcnn_int8.tflite (int8, {params} params)\nalignas(16) const unsigned char textcnn_model[] = {{\n'
cc += "\n".join(lines) + "\n};\n"
cc += f"const unsigned int textcnn_model_len = {len(tflite)};\n"
(OUT / "textcnn_model.cc").write_text(cc, encoding="utf-8")
(OUT / "textcnn_model.h").write_text(
    '#pragma once\nextern const unsigned char textcnn_model[];\nextern const unsigned int textcnn_model_len;\n',
    encoding="utf-8")

metrics = {"vocab": V0, "embedding": V, "E": E, "C": C, "seq_len": SEQ_LEN,
           "intent_params": params, "det_params": DET_PARAMS,
           "total_params": DET_PARAMS + params, "tflite_bytes": len(tflite),
           "acc_keras_val": acc_keras, "acc_tflite_int8_val": acc_tfl,
           "input_dtype": str(ind["dtype"]), "output_dtype": str(outd["dtype"])}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("SAVED", OUT)
print(json.dumps(metrics, indent=2))
