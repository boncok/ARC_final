# -*- coding: utf-8 -*-
"""Generate det_model.cc / det_model.h (C array) from the int8 tflite, baseline firmware style."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", default="export/out/model_int8.tflite")
    ap.add_argument("--outdir", default="export/out")
    ap.add_argument("--also", default="export/firmware_overlay/models",
                    help="copy generated files here too (empty string to skip)")
    ap.add_argument("--symbol", default="det_model", help="C array / symbol base name")
    ap.add_argument("--hname", default="det_model.h", help="header file name")
    ap.add_argument("--ccname", default="det_model.cc", help="source file name")
    a = ap.parse_args()
    tp = (ROOT / a.tflite) if not Path(a.tflite).is_absolute() else Path(a.tflite)
    outdir = (ROOT / a.outdir) if not Path(a.outdir).is_absolute() else Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = tp.read_bytes()

    sym = a.symbol
    h = ("#pragma once\n"
         "/* AUTO-GENERATED from %s - do not edit. */\n" % tp.name +
         "extern const unsigned char %s[];\n" % sym +
         "extern const unsigned int %s_len;\n" % sym)
    lines = ['#include "%s"' % a.hname, "alignas(16) const unsigned char %s[] = {" % sym]
    for i in range(0, len(data), 16):
        chunk = data[i:i + 16]
        lines.append("  " + ", ".join("0x%02x" % b for b in chunk) + ("," if i + 16 < len(data) else ""))
    lines.append("};")
    lines.append("const unsigned int %s_len = %d;" % (sym, len(data)))
    cc = "\n".join(lines) + "\n"

    (outdir / a.ccname).write_text(cc, encoding="utf-8")
    (outdir / a.hname).write_text(h, encoding="utf-8")
    print("[C] %s %.3f MB, array %d bytes (symbol %s)" % (a.ccname, len(cc) / 1e6, len(data), sym))

    if a.also:
        ad = (ROOT / a.also) if not Path(a.also).is_absolute() else Path(a.also)
        ad.mkdir(parents=True, exist_ok=True)
        (ad / a.ccname).write_text(cc, encoding="utf-8")
        (ad / a.hname).write_text(h, encoding="utf-8")
        print("[C] copied to", ad)


if __name__ == "__main__":
    main()
