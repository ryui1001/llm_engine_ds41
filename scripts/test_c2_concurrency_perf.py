#!/usr/bin/env python3
"""
scripts/test_c2_concurrency_perf.py
Milestone 2 Part 4: C=2 Concurrent Decode Speed Benchmark (with ignore_eos=True)
"""

import os
import sys
import time
import json
import urllib.request
import threading
import subprocess

PORT = 8095
BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL_PATH = "models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON = "models/UD-IQ1_M/ds41_expert_placement_256.json"
SERVER_BIN = "./third_party/llama.cpp/build/bin/llama-server"

def send_chat(prompt, max_tokens=64, slot_id=None, ignore_eos=True):
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "cache_prompt": True,
        "stream": False,
        "ignore_eos": ignore_eos
    }
    if slot_id is not None:
        payload["id_slot"] = slot_id
        
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/completion",
        data=data,
        headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    elapsed = time.time() - t0
    return res, elapsed

def main():
    print("=================================================================")
    print("Milestone 2 Part 4: C=2 Concurrent Decode Benchmark (Clean)")
    print("=================================================================")
    
    env = os.environ.copy()
    env["DS41_CUSTOM_FORWARD"] = "1"
    env["DS41_GPU_EXPERTS"] = "224"
    env["DS41_THREADS"] = "32"
    env["DS41_CPU_QTYPE"] = "none"
    env["DS41_EXPERT_PLACEMENT"] = PLACEMENT_JSON
    env["DS41_CUSTOM_PROFILE"] = "0"
    env["DS41_PROFILE"] = "0"
    env["DS41_SKIP_CPU"] = "0"
    
    cmd = [
        "numactl", "--interleave=all",
        SERVER_BIN,
        "-m", MODEL_PATH,
        "--port", str(PORT),
        "-dev", "CUDA0,CUDA1",
        "-sm", "tensor",
        "-ts", "40,48",
        "-ngl", "99",
        "-ot", "per_layer_token_embd\\.weight=CPU",
        "-t", "8",
        "--poll", "0",
        "-lm", "mmap",
        "-lzm", "on",
        "-c", "307200",
        "-np", "2",
        "-fa", "on"
    ]
    
    log_file = "logs/test_c2_perf.log"
    os.makedirs("logs", exist_ok=True)
    f_log = open(log_file, "w")
    
    print("Starting llama-server with -c 307200 -np 2...")
    proc = subprocess.Popen(cmd, stdout=f_log, stderr=subprocess.STDOUT, env=env)
    
    try:
        ready = False
        start = time.time()
        while time.time() - start < 180:
            if proc.poll() is not None:
                print(f"FAILED to start! Process exited with code {proc.returncode}")
                return False
            try:
                req = urllib.request.Request(f"{BASE_URL}/health")
                with urllib.request.urlopen(req, timeout=1) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1)
            
        if not ready:
            print("Server failed to become ready within 180s")
            return False
            
        print("Server is READY!\n")
        
        # Warmup
        print("Warmup 1 token per slot...")
        send_chat("Hello", max_tokens=2, slot_id=0, ignore_eos=True)
        send_chat("Hello", max_tokens=2, slot_id=1, ignore_eos=True)
        print("Warmup complete.\n")
        
        # Test A: Single Slot (C=1) Baseline for 64 tokens
        print("--- Baseline: Single Client (C=1) Decode Speed (64 tokens) ---")
        prompt1 = "Explain the fundamental principles of quantum mechanics, including wave-particle duality and entanglement."
        res_c1, dur_c1 = send_chat(prompt1, max_tokens=64, slot_id=0, ignore_eos=True)
        tok_c1 = res_c1.get('tokens_predicted', 64)
        # prompt eval time vs decode eval time from timings if available
        timings_c1 = res_c1.get('timings', {})
        t_eval_c1 = timings_c1.get('predicted_ms', dur_c1 * 1000.0) / 1000.0
        spd_c1 = tok_c1 / t_eval_c1 if t_eval_c1 > 0 else tok_c1 / dur_c1
        print(f"C=1 Single: {tok_c1} tokens in {t_eval_c1:.2f}s -> {spd_c1:.2f} tok/s\n")
        
        # Test B: Concurrent 2 Clients (C=2) for 64 tokens each
        print("--- Benchmark: Concurrent 2 Clients (C=2) Decode Speed (64 tokens each) ---")
        prompt2 = "Explain the history of computational fluid dynamics, focusing on finite volume methods and turbulence models."
        
        results = [None, None]
        durations = [0.0, 0.0]
        
        def run_slot(idx, p, n_tok):
            r, d = send_chat(p, max_tokens=n_tok, slot_id=idx, ignore_eos=True)
            results[idx] = r
            durations[idx] = d
            
        t_start = time.time()
        th0 = threading.Thread(target=run_slot, args=(0, prompt1, 64))
        th1 = threading.Thread(target=run_slot, args=(1, prompt2, 64))
        th0.start()
        th1.start()
        th0.join()
        th1.join()
        total_wall_time = time.time() - t_start
        
        tok0 = results[0].get('tokens_predicted', 64)
        tok1 = results[1].get('tokens_predicted', 64)
        t_eval0 = results[0].get('timings', {}).get('predicted_ms', durations[0]*1000) / 1000.0
        t_eval1 = results[1].get('timings', {}).get('predicted_ms', durations[1]*1000) / 1000.0
        
        spd0 = tok0 / t_eval0 if t_eval0 > 0 else tok0 / durations[0]
        spd1 = tok1 / t_eval1 if t_eval1 > 0 else tok1 / durations[1]
        agg_spd = (tok0 + tok1) / total_wall_time
        
        print(f"Slot 0 (Agent A): {tok0} tokens in {t_eval0:.2f}s ({spd0:.2f} tok/s)")
        print(f"Slot 1 (Agent B): {tok1} tokens in {t_eval1:.2f}s ({spd1:.2f} tok/s)")
        print(f"C=2 Concurrent Aggregate Speed: {agg_spd:.2f} tok/s (Total {tok0 + tok1} tokens in {total_wall_time:.2f}s)")
        
        return True
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        f_log.close()

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
