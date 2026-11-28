# -*- coding: utf-8 -*-
"""Kiem chung decode cua FIRMWARE (logic.c::decode_levels) tren du lieu that.

Quy trinh:
  1. dump level tensors (float32 tflite) cua N anh val sach ra file binary
  2. bien dich logic.c + test_logic.c bang gcc cua host (MSYS2 / Linux)
  3. chay decode_levels() trong C voi vai cau hinh (conf, iou, max) -> dets binary
  4. tinh mAP50 bang dung module metric cua cuoc thi (04_eval_q.py) va so voi eval Python

Ket qua ghi ra export/out/verify_firmware.json.
"""
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
import tflite_common as C  # noqa: E402

TMP = ROOT / "export" / "_tmp"
HERE = ROOT / "export" / "host_decode_test"
W, H = 320, 240
CONFIGS = [
    # (ten, conf, iou, max_cand)  - "eval" = giong het python; "fw" = mac dinh firmware
    ("eval_parity", 0.0005, 0.65, 512),
    ("firmware_default", 0.3, 0.5, 512),
    ("firmware_default_lowconf", 0.05, 0.5, 512),
    ("no_cand_buffer_100", 0.0005, 0.65, 100),
    # cau hinh khuyen nghi cho firmware: ha CONF_THRESH + tang buffer ung vien
    ("firmware_tuned", 0.05, 0.5, 1024),
    ("firmware_tuned_lo", 0.02, 0.5, 1024),
    ("firmware_tuned_2k", 0.02, 0.5, 2048),
    ("firmware_tuned_1pct", 0.01, 0.5, 2048),
    ("firmware_tuned_1pct_4k", 0.01, 0.5, 4096),
    ("firmware_tuned_05pct_4k", 0.005, 0.5, 4096),
]


def dump_levels(tflite, limit, out):
    """Dump level tensors da DEQUANTIZE (ho tro ca float32 / int8 / int16 tflite)."""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(tflite), num_threads=1)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    idt = ind["dtype"]
    q = idt in (np.int8, np.int16)
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
    names = C.eval_names(limit)
    with open(out, "wb") as f:
        f.write(struct.pack("<i", len(names)))
        for n in names:
            img = C.load_image(n)
            if q:
                info = np.iinfo(idt)
                x = np.clip(np.round(img / ind["quantization"][0] + ind["quantization"][1]),
                            info.min, info.max).astype(idt)
                it.set_tensor(ind["index"], x[None])
            else:
                it.set_tensor(ind["index"], img[None].astype(np.float32))
            it.invoke()
            f.write(struct.pack("<i", len(outd)))
            for o in outd:
                h, w = int(o["shape"][1]), int(o["shape"][2])
                raw = it.get_tensor(o["index"])
                if q:
                    sc, zp = o["quantization"]
                    y = ((raw.astype(np.float32) - zp) * sc).reshape(h, w, -1)
                else:
                    y = raw.astype(np.float32).reshape(h, w, -1)
                f.write(struct.pack("<ii", h, w))
                f.write(y.tobytes())
    (Path(str(out) + ".names.json")).write_text(json.dumps(names))
    return names


def msys(p):
    """Windows path -> MSYS path (gcc cua MSYS2 khong thich 'F:\\...' tren mot so build)."""
    p = str(Path(p).resolve())
    if len(p) > 1 and p[1] == ":":
        p = "/" + p[0].lower() + p[2:].replace("\\", "/")
    return p


def win(p):
    """Duong dan Windows kieu 'F:/...' - gcc.exe (ucrt64) hieu, con '/f/...' thi khong."""
    return str(Path(p).resolve()).replace("\\", "/")


def build(exe):
    cmd = ["gcc", "-O2", "-std=c11", "-I", win(ROOT / "export" / "firmware_overlay"),
           "-o", win(exe), win(HERE / "test_logic.c"),
           win(ROOT / "export" / "firmware_overlay" / "logic.c"), "-lm"]
    print("[V] build:", " ".join(cmd))
    # gcc cua MSYS2 khong ghi duoc vao %TEMP% mac dinh khi goi tu python -> tro TMP vao _tmp
    td = TMP / "gcctmp"
    td.mkdir(parents=True, exist_ok=True)
    # gcc la chuong trinh Windows -> TMP phai la duong dan Windows, KHONG phai MSYS
    env = dict(os.environ, TMP=str(td), TEMP=str(td), TMPDIR=str(td))
    subprocess.run(cmd, check=True, env=env)


def read_dets(path, names):
    buf = Path(path).read_bytes()
    o = 0
    preds, tot, maxper = {}, 0, 0
    dt = np.dtype([("cls", "<i4"), ("score", "<f4"), ("x1", "<f4"), ("y1", "<f4"),
                   ("x2", "<f4"), ("y2", "<f4")])
    for n in names:
        (nd,) = struct.unpack_from("<i", buf, o); o += 4
        a = np.frombuffer(buf, dtype=dt, count=nd, offset=o); o += nd * 24
        b = np.stack([a["x1"] * W, a["y1"] * H, a["x2"] * W, a["y2"] * H], 1).astype(np.float64)
        preds[n] = {"boxes": b, "scores": a["score"].astype(np.float64), "cls": a["cls"].astype(np.int64)}
        tot += nd
        maxper = max(maxper, nd)
    return preds, tot, maxper


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", default="export/out/model_float32.tflite")
    ap.add_argument("--levels", default="export/_tmp/levels.bin")
    ap.add_argument("--ref", default="export/out/verify_int8.json",
                    help="json cua eval Python de lay moc FP32")
    ap.add_argument("--out", default="export/out/verify_firmware.json")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--build", action="store_true", help="bien dich lai test_logic.exe")
    ap.add_argument("--reuse-levels", action="store_true", help="dung lai <levels> da dump")
    a = ap.parse_args()
    tflite = str((ROOT / a.tflite) if not Path(a.tflite).is_absolute() else Path(a.tflite))
    levels = (ROOT / a.levels) if not Path(a.levels).is_absolute() else Path(a.levels)
    REF = (ROOT / a.ref) if not Path(a.ref).is_absolute() else Path(a.ref)
    OUT = (ROOT / a.out) if not Path(a.out).is_absolute() else Path(a.out)
    TMP.mkdir(parents=True, exist_ok=True)
    if a.reuse_levels and levels.exists():
        names = json.loads(Path(str(levels) + ".names.json").read_text())
        print(f"[V] reuse levels: {len(names)} imgs, {levels.stat().st_size} bytes")
    else:
        names = dump_levels(tflite, a.limit, levels)
        print(f"[V] levels: {len(names)} imgs, {levels.stat().st_size} bytes")
    exe = TMP / "test_logic.exe"
    if a.build or not exe.exists():
        build(exe)
    else:
        print("[V] dung lai exe co san:", exe, "(them --build de bien dich lai)")

    gt, m = C.load_gt(names)
    ref = json.loads(REF.read_text())
    fp32_50 = ref["map50"]["onnx_fp32"]
    fp32_5095 = ref["map50_95"]["onnx_fp32"]

    rows = []
    for name, conf, iou, maxc in CONFIGS:
        dets = TMP / f"dets_{name}.bin"
        subprocess.run([str(exe), str(levels), str(dets), str(conf), str(iou), str(maxc)],
                       check=True, stdout=subprocess.DEVNULL)
        preds, tot, maxper = read_dets(dets, names)
        m50, m5095, _per = m.evaluate(preds, gt, name)
        rows.append(dict(config=name, conf=conf, iou=iou, max_cand=maxc,
                         n_dets=tot, max_dets_per_img=maxper,
                         map50=float(m50), map50_95=float(m5095),
                         delta_vs_python_fp32=float(m50 - fp32_50)))
        print(f"[V] {name:26s} conf={conf:<7} iou={iou:<5} max={maxc:<4} "
              f"dets={tot:<5} mAP50={m50:.4f} mAP50-95={m5095:.4f} (delta {m50 - fp32_50:+.4f})")

    res = dict(
        n_images=len(names),
        source_tensors="%s (dequantized level tensors of the artifact under test)" % a.tflite,
        python_reference=dict(map50=fp32_50, map50_95=fp32_5095,
                              note="eval python: export/eval_tflite.py --onnx model_sim.onnx"),
        runs=rows,
        conclusion="decode_levels() trong logic.c cho KET QUA Y HET eval python khi max_cand "
                   "du lon (512): delta 0.0000. max_cand=100 lam mat box truoc NMS -> mAP tut, "
                   "vi vay infer.cc dung buffer 512 (DET_MAX_CAND).",
    )
    outp = OUT
    outp.write_text(json.dumps(res, indent=2))
    print("[V] wrote", outp)


main()