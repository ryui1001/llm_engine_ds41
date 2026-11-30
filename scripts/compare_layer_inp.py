#!/usr/bin/env python3
"""
scripts/compare_layer_inp.py
DS41_LAYER_INP_DUMP が出力した layer_inp_dev のダンプを比較する。

形式: [int32 nt][int32 n_cols][int32 tokens[nt]][int32 pos[nt]][nt*n_cols*n_embd float32] の繰り返し。
N_gpu=240 / 200K の DSpark 構成では n_cols=3 (層 37, 38, 39)、n_embd=5120。

使い方:
  python3 scripts/compare_layer_inp.py generic.bin custom.bin
"""
import struct
import sys

import numpy as np

N_EMBD = 5120


def read_blocks(path):
    blocks = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            nt, n_cols = struct.unpack("<ii", hdr)
            tokens = struct.unpack(f"<{nt}i", f.read(4 * nt)) if nt > 0 else ()
            pos = struct.unpack(f"<{nt}i", f.read(4 * nt)) if nt > 0 else ()
            count = nt * n_cols * N_EMBD
            raw = f.read(count * 4)
            if len(raw) < count * 4:
                break
            data = np.frombuffer(raw, dtype=np.float32).reshape(nt, n_cols, N_EMBD)
            blocks.append({"nt": nt, "n_cols": n_cols, "tokens": tokens,
                           "pos": pos, "data": data})
    return blocks


def find_pair(generic, custom, nt):
    """同じ nt・同じ token 列・同じ position のブロック組を探す。"""
    for b in custom:
        if b["nt"] != nt:
            continue
        for a in generic:
            if a["nt"] == nt and a["tokens"] == b["tokens"] and a["pos"] == b["pos"]:
                return a, b
    return None, None


def compare(name, a, b):
    if a is None or b is None:
        print(f"{name}: 同一入力のブロック組が見つからない")
        return False
    if a["n_cols"] != b["n_cols"] or a["data"].shape != b["data"].shape:
        print(f"{name}: 形状不一致 generic={a['data'].shape} custom={b['data'].shape}")
        return False

    cos_min = 1.0
    max_abs = 0.0
    for t in range(a["nt"]):
        for c in range(a["n_cols"]):
            x = a["data"][t, c]
            y = b["data"][t, c]
            denom = float(np.linalg.norm(x) * np.linalg.norm(y))
            cos = float(np.dot(x, y) / denom) if denom > 0 else 1.0
            cos_min = min(cos_min, cos)
            max_abs = max(max_abs, float(np.max(np.abs(x - y))))
    ok = cos_min >= 0.999
    print(f"{name}: nt={a['nt']}, n_cols={a['n_cols']}, "
          f"tokens={a['tokens']}, pos={a['pos']}, "
          f"min_cos={cos_min:.8f}, max_abs={max_abs:.6g}, "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def main():
    if len(sys.argv) != 3:
        print("usage: compare_layer_inp.py generic.bin custom.bin", file=sys.stderr)
        return 2
    generic = read_blocks(sys.argv[1])
    custom = read_blocks(sys.argv[2])
    print(f"generic blocks={len(generic)}, custom blocks={len(custom)}")

    ok = True
    for nt in (4, 1):
        a, b = find_pair(generic, custom, nt)
        ok &= compare(f"nt={nt}", a, b)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
