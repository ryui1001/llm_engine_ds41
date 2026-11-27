# scripts/bench_suite.py
import argparse
import asyncio
import json
import os
import sys
import time
import urllib.request
import urllib.error
import threading
import uuid
from typing import Dict, Any, List, Optional

class HardwareMonitor:
    def __init__(self, interval_sec: float = 0.05):
        self.interval_sec = interval_sec
        self.running = False
        self.thread = None
        self.gpu_vram_peaks_mb = [0.0, 0.0, 0.0]
        self.host_ram_peak_mb = 0.0
        self.ssd_start_sectors = 0
        self.ssd_end_sectors = 0

    def _get_ssd_sectors(self) -> int:
        # Read /proc/diskstats for nvme0n1
        sectors = 0
        try:
            with open("/proc/diskstats", "r") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 6 and "nvme" in parts[2]:
                        sectors += int(parts[5]) # 5th field after dev is sectors read
        except Exception:
            pass
        return sectors

    def _get_host_ram_mb(self) -> float:
        try:
            with open("/proc/meminfo", "r") as f:
                mem_total = 0
                mem_avail = 0
                for line in f:
                    if line.startswith("MemTotal:"):
                        mem_total = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        mem_avail = int(line.split()[1])
                return (mem_total - mem_avail) / 1024.0
        except Exception:
            return 0.0

    def _get_gpu_vram_mb(self) -> List[float]:
        try:
            # Quick query via nvidia-smi
            cmd = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"
            with os.popen(cmd) as p:
                lines = p.read().strip().split("\n")
                return [float(x.strip()) for x in lines if x.strip()]
        except Exception:
            return [0.0, 0.0, 0.0]

    def _monitor_loop(self):
        while self.running:
            ram = self._get_host_ram_mb()
            if ram > self.host_ram_peak_mb:
                self.host_ram_peak_mb = ram
            
            gpus = self._get_gpu_vram_mb()
            for i, val in enumerate(gpus):
                if i < len(self.gpu_vram_peaks_mb) and val > self.gpu_vram_peaks_mb[i]:
                    self.gpu_vram_peaks_mb[i] = val
            
            time.sleep(self.interval_sec)

    def start(self):
        self.running = True
        self.gpu_vram_peaks_mb = [0.0, 0.0, 0.0]
        self.host_ram_peak_mb = self._get_host_ram_mb()
        self.ssd_start_sectors = self._get_ssd_sectors()
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()

    def stop(self) -> Dict[str, Any]:
        self.running = False
        if self.thread:
            self.thread.join(timeout=0.5)
        self.ssd_end_sectors = self._get_ssd_sectors()
        read_sectors = max(0, self.ssd_end_sectors - self.ssd_start_sectors)
        read_bytes = read_sectors * 512 # Standard sector size
        
        return {
            "gpu_vram_peaks_mb": [round(x, 1) for x in self.gpu_vram_peaks_mb],
            "host_ram_peak_mb": round(self.host_ram_peak_mb, 1),
            "ssd_read_bytes": read_bytes,
            "ssd_read_mb": round(read_bytes / (1024.0 * 1024.0), 2)
        }

def run_single_benchmark(
    api_url: str,
    model_name: str,
    prompt_data: Dict[str, Any],
    sampling_mode: str = "deterministic",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    seed: int = 42,
    is_warmup: bool = False,
    is_multiturn: bool = False,
    extra_headers: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    
    messages = []
    if prompt_data.get("system_prompt"):
        messages.append({"role": "system", "content": prompt_data["system_prompt"]})
    
    user_content = prompt_data.get("user_prompt", "")
    if is_warmup and not is_multiturn:
        # Prepend unique UUID to bypass Prefix Cache
        user_content = f"// [Nonce: {uuid.uuid4()}]\n" + user_content
        
    messages.append({"role": "user", "content": user_content})
    
    if is_multiturn and prompt_data.get("followup_prompt"):
        # Simulate multi-turn
        messages.append({"role": "assistant", "content": "Understood. Proceeding with the requested instructions."})
        messages.append({"role": "user", "content": prompt_data["followup_prompt"]})

    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if seed is not None:
        payload["seed"] = seed
    if prompt_data.get("reasoning_effort"):
        payload["reasoning_effort"] = prompt_data["reasoning_effort"]

    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)

    req_data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(api_url, data=req_data, headers=headers, method="POST")

    monitor = HardwareMonitor()
    monitor.start()

    t_start = time.perf_counter()
    t_first_token: Optional[float] = None
    output_tokens = 0
    output_text = []

    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    choices = chunk.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content") or delta.get("reasoning_content") or delta.get("text") or ""
                        if content:
                            if t_first_token is None:
                                t_first_token = time.perf_counter()
                            output_tokens += 1
                            output_text.append(content)
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        monitor.stop()
        raise RuntimeError(f"Request failed: {e}")

    t_end = time.perf_counter()
    hw_metrics = monitor.stop()

    if t_first_token is None:
        t_first_token = t_end

    ttft_sec = t_first_token - t_start
    ttft_ms = ttft_sec * 1000.0
    total_time_sec = t_end - t_start
    decode_time_sec = max(1e-6, t_end - t_first_token)
    
    decode_tokens = max(0, output_tokens - 1)
    decode_tok_per_sec = decode_tokens / decode_time_sec if decode_time_sec > 0 else 0.0
    
    approx_input_tokens = prompt_data.get("approx_tokens", 100)
    prefill_tok_per_sec = approx_input_tokens / ttft_sec if ttft_sec > 0 else 0.0

    full_output = "".join(output_text)

    return {
        "prompt_name": prompt_data.get("name", "unknown"),
        "category": prompt_data.get("category", "unknown"),
        "approx_input_tokens": approx_input_tokens,
        "sampling_mode": sampling_mode,
        "cache_mode": "multiturn" if is_multiturn else ("warm" if is_warmup else "cold"),
        "ttft_ms": round(ttft_ms, 2),
        "total_time_sec": round(total_time_sec, 3),
        "decode_time_sec": round(decode_time_sec, 3),
        "prefill_tok_per_sec": round(prefill_tok_per_sec, 2),
        "decode_tok_per_sec": round(decode_tok_per_sec, 2),
        "output_tokens": output_tokens,
        "output_text": full_output,
        **hw_metrics
    }

def run_concurrent_benchmarks(
    api_url: str,
    model_name: str,
    prompt_data: Dict[str, Any],
    concurrency: int = 2,
    **kwargs
) -> List[Dict[str, Any]]:
    results = [None] * concurrency
    errors = [None] * concurrency

    def worker(idx: int):
        try:
            results[idx] = run_single_benchmark(
                api_url=api_url,
                model_name=model_name,
                prompt_data=prompt_data,
                **kwargs
            )
        except Exception as e:
            errors[idx] = e

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for e in errors:
        if e:
            raise e
    return results

def run_full_suite(
    api_url: str,
    model_name: str,
    engine_name: str,
    prompts_dir: str,
    output_path: str,
    include_64k: bool = False,
    prompt_filter: Optional[List[str]] = None,
    max_tokens_det: int = 512,
    max_tokens_rec: int = 1024,
    sampling_modes_filter: Optional[List[str]] = None
) -> Dict[str, Any]:
    
    print(f"============================================================")
    print(f"=== Running Common Benchmark Suite ===")
    print(f"Engine: {engine_name} | Model: {model_name}")
    print(f"Endpoint: {api_url}")
    print(f"Output: {output_path}")
    if prompt_filter:
        print(f"Prompt Filter: {prompt_filter}")
    print(f"Max Tokens: det={max_tokens_det}, rec={max_tokens_rec}")
    print(f"============================================================")

    # Collect prompts
    prompt_files = sorted([f for f in os.listdir(prompts_dir) if f.endswith(".json")])
    if not include_64k:
        prompt_files = [f for f in prompt_files if "64k" not in f]
    if prompt_filter:
        prompt_files = [f for f in prompt_files if any(filt in f for filt in prompt_filter)]

    # Load existing results if output_path exists to support incremental appending
    suite_results = []
    if os.path.exists(output_path):
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
                if isinstance(existing_data, dict) and "results" in existing_data:
                    suite_results = existing_data["results"]
        except Exception:
            pass
    
    def save_checkpoint():
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        report_payload = {
            "engine_name": engine_name,
            "model_name": model_name,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "results": suite_results
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, ensure_ascii=False, indent=2)

    all_sampling_configs = [
        ("deterministic", 0.0, 1.0, max_tokens_det, 42),
        ("recommended", 1.0, 1.0, max_tokens_rec, None)
    ]
    if sampling_modes_filter:
        sampling_configs = [c for c in all_sampling_configs if c[0] in sampling_modes_filter]
    else:
        sampling_configs = all_sampling_configs

    for pfile in prompt_files:
        ppath = os.path.join(prompts_dir, pfile)
        with open(ppath, "r", encoding="utf-8") as f:
            pdata = json.load(f)

        for sname, temp, top_p, max_tok, seed in sampling_configs:
            # 1. Cold Run (Concurrency = 1)
            print(f"\n[Running] {pdata['name']} | {sname} | Cold (C=1)...")
            res_cold = run_single_benchmark(
                api_url=api_url,
                model_name=model_name,
                prompt_data=pdata,
                sampling_mode=sname,
                temperature=temp,
                top_p=top_p,
                max_tokens=max_tok,
                seed=seed,
                is_warmup=False
            )
            res_cold["concurrency"] = 1
            suite_results.append(res_cold)
            save_checkpoint()
            print(f"  -> TTFT: {res_cold['ttft_ms']} ms | Decode: {res_cold['decode_tok_per_sec']} tok/s | Out: {res_cold['output_tokens']} tok")

            # 2. Warm Run (Concurrency = 1, prefix cache bypassed)
            print(f"[Running] {pdata['name']} | {sname} | Warm (C=1)...")
            res_warm = run_single_benchmark(
                api_url=api_url,
                model_name=model_name,
                prompt_data=pdata,
                sampling_mode=sname,
                temperature=temp,
                top_p=top_p,
                max_tokens=max_tok,
                seed=seed,
                is_warmup=True
            )
            res_warm["concurrency"] = 1
            suite_results.append(res_warm)
            save_checkpoint()
            print(f"  -> TTFT: {res_warm['ttft_ms']} ms | Decode: {res_warm['decode_tok_per_sec']} tok/s")

            # 3. Multi-turn Run (Prefix Cache Hit TTFT test)
            print(f"[Running] {pdata['name']} | {sname} | Multi-turn (Cache Hit)...")
            res_multi = run_single_benchmark(
                api_url=api_url,
                model_name=model_name,
                prompt_data=pdata,
                sampling_mode=sname,
                temperature=temp,
                top_p=top_p,
                max_tokens=max_tok,
                seed=seed,
                is_multiturn=True
            )
            res_multi["concurrency"] = 1
            suite_results.append(res_multi)
            save_checkpoint()
            print(f"  -> TTFT (Cache Hit): {res_multi['ttft_ms']} ms | Decode: {res_multi['decode_tok_per_sec']} tok/s")

            # 4. Concurrency = 2 Run (for 512 and 4k lengths)
            if pdata.get("approx_tokens", 0) <= 4096:
                print(f"[Running] {pdata['name']} | {sname} | Concurrency = 2...")
                c_results = run_concurrent_benchmarks(
                    api_url=api_url,
                    model_name=model_name,
                    prompt_data=pdata,
                    concurrency=2,
                    sampling_mode=sname,
                    temperature=temp,
                    top_p=top_p,
                    max_tokens=max_tok,
                    seed=seed,
                    is_warmup=True
                )
                for idx, r in enumerate(c_results):
                    r["concurrency"] = 2
                    r["concurrent_client_id"] = idx
                    suite_results.append(r)
                save_checkpoint()
                avg_ttft = sum(r['ttft_ms'] for r in c_results) / 2.0
                total_tok_s = sum(r['decode_tok_per_sec'] for r in c_results)
                print(f"  -> Avg TTFT: {avg_ttft:.1f} ms | Combined Decode: {total_tok_s:.1f} tok/s")

    report_payload = {
        "engine_name": engine_name,
        "model_name": model_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": suite_results
    }

    save_checkpoint()
    print(f"\nSaved full benchmark suite results to: {output_path}")
    return report_payload

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Common Benchmark Suite for LLM Inference Engines")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8081/v1", help="API base URL")
    parser.add_argument("--engine-name", type=str, default="Strata", help="Inference engine name")
    parser.add_argument("--model-name", type=str, default="DeepSeek-V4.1-Flash", help="Model name")
    parser.add_argument("--prompts-dir", type=str, default="benchmarks/prompts", help="Prompts directory")
    parser.add_argument("--output", type=str, default="benchmarks/results/benchmark_result.json", help="Output JSON")
    parser.add_argument("--include-64k", action="store_true", help="Include 64k prompts")
    parser.add_argument("--prompts", type=str, default=None, help="Comma-separated list of prompt name substrings to run")
    parser.add_argument("--sampling-modes", type=str, default=None, help="Comma-separated list of sampling modes (deterministic,recommended)")
    parser.add_argument("--max-tokens-det", type=int, default=512, help="Max tokens for deterministic run")
    parser.add_argument("--max-tokens-rec", type=int, default=1024, help="Max tokens for recommended run")

    args = parser.parse_args()
    api_url = f"{args.base_url.rstrip('/')}/chat/completions"
    prompt_filter = [p.strip() for p in args.prompts.split(",")] if args.prompts else None
    sampling_modes_filter = [s.strip() for s in args.sampling_modes.split(",")] if args.sampling_modes else None
    run_full_suite(
        api_url=api_url,
        model_name=args.model_name,
        engine_name=args.engine_name,
        prompts_dir=args.prompts_dir,
        output_path=args.output,
        include_64k=args.include_64k,
        prompt_filter=prompt_filter,
        max_tokens_det=args.max_tokens_det,
        max_tokens_rec=args.max_tokens_rec,
        sampling_modes_filter=sampling_modes_filter
    )
