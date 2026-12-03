#!/usr/bin/env python3
"""T4：ルート記録からの層別配置推定（オフライン・GPU 非使用）。

配置用データと評価用データを分離し、層別頻度配置での期待 CPU ヒット数と
k+1 連続トークンの CPU 側 expert 和集合を求める。推測値は出力しない。
"""

import argparse
import json
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set

DEFAULT_KS = (0, 1, 3)


class SampleOverlapError(ValueError):
    """配置用データと評価用データに共通の文書・系列がある。"""


def load_routing(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if isinstance(raw, dict):
        raw = raw.get("records", raw.get("routing_log", []))
    if not isinstance(raw, list):
        raise ValueError("routing record must be a list or an object with records")
    return [normalize_record(record) for record in raw]


def normalize_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    """1 レコードを {doc, token, layers: {layer: [expert, ...]}} に正規化する。"""
    if "layers" in record:
        layers: Dict[int, List[int]] = {}
        for layer, experts in record["layers"].items():
            layers[int(layer)] = [int(expert) for expert in experts]
        return {
            "doc": str(record.get("doc", record.get("doc_id", record.get("series", "")))),
            "token": int(record.get("token", record.get("token_index", 0))),
            "layers": layers,
        }
    if "layer" in record:
        layer = int(record["layer"])
        experts = record.get("expert_ids", record.get("selected", record.get("experts", [])))
        return {
            "doc": str(record.get("doc", record.get("doc_id", record.get("series", "")))),
            "token": int(record.get("token", record.get("token_index", 0))),
            "layers": {layer: [int(expert) for expert in experts]},
        }
    raise ValueError(f"unrecognized routing record: {sorted(record)}")


def merge_records(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """同じ doc/token のレコードを 1 つにまとめる。"""
    merged: Dict[tuple, Dict[int, List[int]]] = {}
    for record in records:
        key = (record["doc"], record["token"])
        bucket = merged.setdefault(key, {})
        for layer, experts in record["layers"].items():
            bucket.setdefault(layer, []).extend(experts)
    return [
        {"doc": doc, "token": token, "layers": layers}
        for (doc, token), layers in sorted(merged.items())
    ]


def series_ids(records: Iterable[Dict[str, Any]]) -> Set[tuple]:
    return {(record["doc"], record["token"]) for record in records}


def assert_independent(
    train_records: Iterable[Dict[str, Any]], eval_records: Iterable[Dict[str, Any]]
) -> None:
    overlap = series_ids(train_records) & series_ids(eval_records)
    if overlap:
        sample = ", ".join(f"{doc}:{token}" for doc, token in sorted(overlap)[:5])
        raise SampleOverlapError(f"配置用と評価用に共通の系列があります: {sample}")


def layer_frequencies(records: Sequence[Dict[str, Any]]) -> Dict[int, Counter]:
    frequencies: Dict[int, Counter] = {}
    for record in records:
        for layer, experts in record["layers"].items():
            counter = frequencies.setdefault(int(layer), Counter())
            counter.update(int(expert) for expert in experts)
    return frequencies


def hot_sets(
    frequencies: Mapping[int, Counter], gpu_per_layer: Mapping[int, int]
) -> Dict[int, Set[int]]:
    """層ごとに頻度上位の expert を GPU に置く仮説。同点は ID の昇順で決める。"""
    result: Dict[int, Set[int]] = {}
    for layer, count in gpu_per_layer.items():
        ranked = sorted(
            frequencies.get(layer, Counter()).items(), key=lambda item: (-item[1], item[0])
        )
        result[int(layer)] = {expert for expert, _ in ranked[: int(count)]}
    return result


def cpu_experts(
    record: Mapping[str, Any], hot: Mapping[int, Set[int]]
) -> Dict[int, Set[int]]:
    return {
        int(layer): {int(expert) for expert in experts if int(expert) not in hot.get(int(layer), set())}
        for layer, experts in record["layers"].items()
    }


def expected_cpu_hits(
    records: Sequence[Dict[str, Any]], hot: Mapping[int, Set[int]]
) -> Dict[str, Any]:
    per_layer: Counter = Counter()
    total = 0
    for record in records:
        for layer, experts in cpu_experts(record, hot).items():
            per_layer[layer] += len(experts)
            total += len(experts)
    return {
        "per_layer_cpu_hits": dict(sorted(per_layer.items())),
        "total_cpu_hits": total,
        "tokens": len(records),
        "cpu_hits_per_token": total / len(records) if records else 0.0,
    }


def union_sizes(
    records: Sequence[Dict[str, Any]], hot: Mapping[int, Set[int]],
    ks: Sequence[int] = DEFAULT_KS, start: int = 0,
) -> Dict[int, Dict[int, Set[int]]]:
    """先頭から k+1 連続トークンの CPU 側 expert 和集合を層別に求める。

    `start` を指定するとウィンドウの開始位置をずらせる（既定は 0）。
    """
    cpu_per_token = [cpu_experts(record, hot) for record in records]
    result: Dict[int, Dict[int, Set[int]]] = {}
    for k in ks:
        window = cpu_per_token[start:start + k + 1]
        per_layer: Dict[int, Set[int]] = {}
        for item in window:
            for layer, experts in item.items():
                per_layer.setdefault(int(layer), set()).update(experts)
        result[int(k)] = per_layer
    return result


def main(argv: list = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="配置用ルート記録 JSON")
    parser.add_argument("--eval", required=True, help="評価用ルート記録 JSON")
    parser.add_argument("--gpu-per-layer", required=True,
                        help='層ごとの GPU 枠 JSON（例: {"0": 2, "1": 1}）')
    parser.add_argument("--ks", default="0,1,3")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    train = merge_records(load_routing(args.train))
    evaluation = merge_records(load_routing(args.eval))
    assert_independent(train, evaluation)
    with open(args.gpu_per_layer, "r", encoding="utf-8") as handle:
        gpu_per_layer = {int(layer): int(count) for layer, count in json.load(handle).items()}
    frequencies = layer_frequencies(train)
    hot = hot_sets(frequencies, gpu_per_layer)
    ks = [int(value) for value in args.ks.split(",") if value]
    result = {
        "train_records": len(train),
        "eval_records": len(evaluation),
        "gpu_per_layer": gpu_per_layer,
        "expected": expected_cpu_hits(evaluation, hot),
        "union_sizes": {
            str(k): {str(layer): sorted(experts) for layer, experts in layers.items()}
            for k, layers in union_sizes(evaluation, hot, ks).items()
        },
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(result["expected"]["cpu_hits_per_token"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
