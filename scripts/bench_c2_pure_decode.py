#!/usr/bin/env python3
"""
scripts/bench_c2_pure_decode.py
Milestone 2 Part 4: 両スロットのプロンプトを事前キャッシュした状態での純粋 C=2 同時デコード速度計測
"""

import os
import sys
import time
import json
import urllib.request
import threading
import subprocess

PORT = 8096
BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL_PATH = "models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON = "models/UD-IQ1_M/ds41_expert_placement_256.json"
SERVER_BIN = "./third_party/llama.cpp/build/bin/llama-server"

def send_chat(prompt, max_tokens=64, slot_id=0, ignore_eos=True):
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "cache_prompt": True,
        "stream": False,
        "ignore_eos": ignore_eos,
        "id_slot": slot_id
    }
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
    print("C=2 Pure Concurrent Decode Speed Benchmark (Cached Prefill)")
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
    
    log_file = "logs/bench_c2_pure.log"
    os.makedirs("logs", exist_ok=True)
    f_log = open(log_file, "w")
    
    print("Starting llama-server...")
    proc = subprocess.Popen(cmd, stdout=f_log, stderr=subprocess.STDOUT, env=env)
    
    try:
        ready = False
        start = time.time()
        while time.time() - start < 180:
            if proc.poll() is not None:
                print(f"FAILED! Returncode={proc.returncode}")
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
            print("Server failed to become ready")
            return False
        print("Server is READY!\n")
        
        # Step 1: Pre-fill prompts for Slot 0 and Slot 1 (1 token output)
        prompt_a = "Agent A task: Write a detailed description of high performance computing architectures."
        prompt_b = "Agent B task: Write a detailed description of fluid dynamics numerical simulation algorithms."
        
        print("Pre-filling prompt for Slot 0...")
        send_chat(prompt_a, max_tokens=1, slot_id=0)
        print("Pre-filling prompt for Slot 1...")
        send_chat(prompt_b, max_tokens=1, slot_id=1)
        print("Pre-fill complete (both KV caches populated).\n")
        
        # Step 2: Now run concurrent generation of 64 tokens from the populated slots!
        print("Launching C=2 concurrent generation (64 tokens each)...")
        results = [None, None]
        durations = [0.0, 0.0]
        
        barrier = threading.Barrier(2)
        
        def worker(slot, p):
            barrier.wait()
            r, d = send_chat(p, max_tokens=64, slot_id=slot, ignore_eos=True)
            results[slot] = r
            durations[slot] = d
            
        t_start = time.time()
        t0 = threading.Thread(target=worker, args=(0, prompt_a))
        t1 = threading.Thread(target=worker, args=(1, prompt_b))
        t0.start()
        t1.start()
        t0.join()
        t1.join()
        wall_time = time.time() - t_start
        
        tok0 = results[0].get('tokens_predicted', 64)
        tok1 = results[1].get('tokens_predicted', 64)
        total_tokens = tok0 + tok1
        
        t_eval0 = results[0].get('timings', {}).get('predicted_ms', durations[0]*1000) / 1000.0
        t_eval1 = results[1].get('timings', {}).get('predicted_ms', durations[1]*1000) / 1000.0
        
        spd0 = tok0 / t_eval0 if t_eval0 > 0 else tok0 / durations[0]
        spd1 = tok1 / t_eval1 if t_eval1 > 0 else tok1 / durations[1]
        agg_spd = total_tokens / wall_time
        
        print(f"\n=================== RESULTS ===================")
        print(f"Slot 0 (Agent A): {tok0} tokens in {t_eval0:.2f}s ({spd0:.2f} tok/s)")
        print(f"Slot 1 (Agent B): {tok1} tokens in {t_eval1:.2f}s ({spd1:.2f} tok/s)")
        print(f"C=2 Concurrent Aggregate Speed: {agg_spd:.2f} tok/s (Total {total_tokens} tokens in {wall_time:.2f}s)")
        print(f"===============================================")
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
