#!/usr/bin/env python3
"""
scripts/compare_moe_dump.py
DS41_MOE_DUMP が出力したレイヤ 0 の CPU MoE 入出力を generic / custom で比較する。

形式:
  int32 il, int32 n_tok, int32 n_embd,
  int32 cpu_n[n_tok],
  int32 slots[n_tok*16],
  float weights[n_tok*16],
  float hidden_in[n_tok*n_embd],
  float hidden_out[n_tok*n_embd]
"""
import struct
import sys

import numpy as np


def read_records(path):
    out = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(32)
            if len(hdr) < 32:
                break
            il, nt, ne, dispatch, req, done, dev0, comb0 = struct.unpack("<8i", hdr)
            cpu_n = np.frombuffer(f.read(4 * nt), dtype=np.int32)
            slots = np.frombuffer(f.read(4 * nt * 16), dtype=np.int32).reshape(nt, 16)
            weights = np.frombuffer(f.read(4 * nt * 16), dtype=np.float32).reshape(nt, 16)
            hin = np.frombuffer(f.read(4 * nt * ne), dtype=np.float32).reshape(nt, ne)
            hout = np.frombuffer(f.read(4 * nt * ne), dtype=np.float32).reshape(nt, ne)
            out.append(dict(il=il, nt=nt, ne=ne, dispatch=dispatch, req=req, done=done,
                            dev0=dev0, comb0=comb0, cpu_n=cpu_n, slots=slots,
                            weights=weights, hin=hin, hout=hout))
    return out


def cos(a, b):
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / den) if den > 0 else 1.0


def main():
    if len(sys.argv) != 3:
        print("usage: compare_moe_dump.py generic.bin custom.bin", file=sys.stderr)
        return 2
    g = read_records(sys.argv[1])
    c = read_records(sys.argv[2])
    print(f"generic records={len(g)}, custom records={len(c)}")
    n = min(len(g), len(c))
    ok = True
    for i in range(n):
        a, b = g[i], c[i]
        if a["nt"] != b["nt"] or a["ne"] != b["ne"]:
            print(f"[{i}] shape mismatch {a['nt']}x{a['ne']} vs {b['nt']}x{b['ne']}")
            ok = False
            continue
        cpu_same = np.array_equal(a["cpu_n"], b["cpu_n"])
        slot_same = np.array_equal(a["slots"], b["slots"])
        w_diff = float(np.max(np.abs(a["weights"] - b["weights"])))
        hin_cos = min(cos(a["hin"][t], b["hin"][t]) for t in range(a["nt"]))
        hin_abs = float(np.max(np.abs(a["hin"] - b["hin"])))
        hout_cos = min(cos(a["hout"][t], b["hout"][t]) for t in range(a["nt"]))
        hout_abs = float(np.max(np.abs(a["hout"] - b["hout"])))
        rec_ok = cpu_same and slot_same and w_diff == 0.0 and hin_cos >= 0.999 and hout_cos >= 0.999
        ok = ok and rec_ok
        print(f"[{i}] nt={a['nt']} gen(g)={a['dispatch']}/{a['req']}/{a['done']}/{a['dev0']}/{a['comb0']} "
              f"gen(c)={b['dispatch']}/{b['req']}/{b['done']}/{b['dev0']}/{b['comb0']} "
              f"cpu_n={cpu_same} slots={slot_same} "
              f"w_maxdiff={w_diff:.6g} hin_cos={hin_cos:.8f} hin_abs={hin_abs:.6g} "
              f"hout_cos={hout_cos:.8f} hout_abs={hout_abs:.6g} "
              f"{'PASS' if rec_ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
