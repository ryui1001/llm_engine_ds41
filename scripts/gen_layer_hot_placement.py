#!/usr/bin/env python3
"""T5：層別ホット配置 JSON を生成する（配置変更は明示時にのみ適用）。

出力形式は既存の `ds41_expert_placement.json` と同じ `{ "<layer>": [expert, ...] }`。
hot_order に並べた expert から先把に GPU 枠が割り当てられる。既定の
`--legacy` では空の hot_order を出力し、従来の昇順配置と同じ挙動になる。
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Mapping


def build_placement(
    frequencies: Mapping[int, Mapping[int, int]],
    gpu_per_layer: Mapping[int, int],
    layers: int = 40,
    legacy: bool = False,
) -> Dict[str, List[int]]:
    result: Dict[str, List[int]] = {}
    for layer in range(layers):
        if legacy:
            result[str(layer)] = []
            continue
        counter = Counter(frequencies.get(layer, {}))
        ranked = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        result[str(layer)] = [expert for expert, _ in ranked[: gpu_per_layer.get(layer, 0)]]
    return result


def main(argv: list = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freq", default=None,
                        help="層別頻度 JSON（analyze_layer_placement.py の出力）")
    parser.add_argument("--gpu-per-layer", default=None,
                        help='層ごとの GPU 枠 JSON（例: {"0": 2}）')
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--legacy", action="store_true", help="空の hot_order を出力する")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if not args.legacy and (args.freq is None or args.gpu_per_layer is None):
        parser.error("--freq と --gpu-per-layer が必要です（--legacy を指定する場合は不要）")
    frequencies: Dict[int, Counter] = {}
    if args.freq:
        with open(args.freq, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        raw = raw.get("frequencies", raw)
        frequencies = {int(layer): Counter({int(k): int(v) for k, v in counts.items()})
                       for layer, counts in raw.items()}
    gpu_per_layer: Dict[int, int] = {}
    if args.gpu_per_layer:
        with open(args.gpu_per_layer, "r", encoding="utf-8") as handle:
            gpu_per_layer = {int(layer): int(count) for layer, count in json.load(handle).items()}
    placement = build_placement(frequencies, gpu_per_layer, args.layers, args.legacy)
    Path(args.out).write_text(json.dumps(placement, indent=2) + "\n", encoding="utf-8")
    print(f"[gen_layer_hot_placement] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
