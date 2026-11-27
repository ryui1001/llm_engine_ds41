# scripts/extract_strata_baseline.py
import json
import os
import sys

SRC_PATH = "/home/inui/デスクトップ/interests/local_llm/reports/model-comparison-20261108/deepseek-results.json"
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "results", "strata_iq2xxs.json")

def main():
    if not os.path.exists(SRC_PATH):
        print(f"Error: source results not found at {SRC_PATH}", file=sys.stderr)
        sys.exit(1)

    with open(SRC_PATH, "r", encoding="utf-8") as f:
        src = json.load(f)

    # Convert to structured benchmark result format
    results = []
    for item in src.get("speed", []):
        iid = item.get("id")
        scale = item.get("nominal_input_scale")
        
        # Cold
        cold = item.get("cold", {})
        c_timings = cold.get("timings", {})
        results.append({
            "test_id": f"{iid}-cold",
            "nominal_input_tokens": scale,
            "condition": "cold",
            "prompt_tokens": cold.get("usage", {}).get("prompt_tokens"),
            "completion_tokens": cold.get("usage", {}).get("completion_tokens"),
            "ttft_ms": c_timings.get("prompt_ms"),
            "prefill_tok_per_sec": c_timings.get("prompt_per_second"),
            "decode_tok_per_sec": c_timings.get("predicted_per_second"),
            "draft_tokens": c_timings.get("draft_n"),
            "draft_accepted": c_timings.get("draft_n_accepted"),
            "output_text": cold.get("message", {}).get("content")
        })

        # Warm
        warm = item.get("warm", {})
        w_timings = warm.get("timings", {})
        results.append({
            "test_id": f"{iid}-warm",
            "nominal_input_tokens": scale,
            "condition": "warm",
            "prompt_tokens": warm.get("usage", {}).get("prompt_tokens"),
            "completion_tokens": warm.get("usage", {}).get("completion_tokens"),
            "ttft_ms": w_timings.get("prompt_ms"),
            "prefill_tok_per_sec": w_timings.get("prompt_per_second"),
            "decode_tok_per_sec": w_timings.get("predicted_per_second"),
            "draft_tokens": w_timings.get("draft_n"),
            "draft_accepted": w_timings.get("draft_n_accepted"),
            "cached_tokens": warm.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens"),
            "output_text": warm.get("message", {}).get("content")
        })

    payload = {
        "engine_name": "Strata 0.1.58",
        "model_name": "DeepSeek-V4.1-Flash-UD-IQ2_XXS + Engram Q6_K",
        "source": "reports/model-comparison-20261108/deepseek-results.json",
        "measured_date": "2026-11-08",
        "hardware": {
            "gpus": ["RTX A6000 48GB", "RTX A6000 48GB"],
            "nvlink": "4 Links (NV4)",
            "memory_limit_gib": 112,
            "reserve_vram_mib_per_gpu": 4096,
            "context_window": 200000,
            "dspark": "Q8_0 on",
            "dspark_block": 3
        },
        "model_files": {
            "path": "/home/inui/デスクトップ/interests/local_llm/reports/model-comparison-20261108/model-q6k/UD-IQ2_XXS",
            "size_gib": 305.0
        },
        "summary": {
            "prefill_1k_median_tps": 122.7,
            "prefill_8k_median_tps": 416.6,
            "prefill_32k_median_tps": 687.6,
            "decode_median_tps": 37.1,
            "continuation_prefill_median_ms": 224.0,
            "objective_tasks_accuracy": "20/20 (100%)",
            "autonomous_coding_pass": "3/3 (100%)"
        },
        "speed_results": results,
        "quality_results": src.get("quality", []),
        "agent_tasks": src.get("agents", [])
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Successfully converted and saved complete Strata baseline to: {OUT_PATH}")
    print(f"Total speed benchmark points: {len(results)}")
    print(f"Summary: Prefill 8K={payload['summary']['prefill_8k_median_tps']} tok/s, Decode={payload['summary']['decode_median_tps']} tok/s")

if __name__ == "__main__":
    main()
