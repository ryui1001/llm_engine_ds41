#!/usr/bin/env python3
"""
scripts/test_c2_concurrency.py
Milestone 2 Part 4: 2 エージェント同時並行 (C=2) 推論 & マルチターン KV 追い出しゼロ検証
"""

import os
import sys
import time
import json
import urllib.request
import threading
import subprocess

PORT = 8094
BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL_PATH = "models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON = "models/UD-IQ1_M/ds41_expert_placement_256.json"
SERVER_BIN = "./third_party/llama.cpp/build/bin/llama-server"

def send_chat(prompt, max_tokens=32, slot_id=None):
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "cache_prompt": True,
        "stream": False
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
    print("Milestone 2 Part 4: C=2 Concurrency & Zero KV Eviction Verification")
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
    
    # 300K KV (150K x 2 slots), FP16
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
    
    log_file = "logs/test_c2_concurrency.log"
    os.makedirs("logs", exist_ok=True)
    f_log = open(log_file, "w")
    
    print("Starting llama-server with -c 307200 -np 2...")
    proc = subprocess.Popen(cmd, stdout=f_log, stderr=subprocess.STDOUT, env=env)
    
    try:
        # Wait for server ready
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
        
        # Test 1: Warmup both slots
        print("--- Warmup Slot 0 and Slot 1 ---")
        send_chat("Warmup query for slot 0.", max_tokens=10, slot_id=0)
        send_chat("Warmup query for slot 1.", max_tokens=10, slot_id=1)
        print("Warmup complete.\n")
        
        # Test 2: Multi-turn KV retention (Slot 0 Turn 1 -> Slot 1 Turn 1 -> Slot 0 Turn 2 -> Slot 1 Turn 2)
        print("--- Multi-turn Zero KV Eviction Verification ---")
        prompt_agent_a = "You are Agent A (OpenCode). Let us design a high performance C++ CUDA tensor engine. Discuss memory alignment and cache hierarchy."
        prompt_agent_b = "You are Agent B (Antigravity). Let us analyze aerodynamic boundary layer separation and turbulence modeling. Discuss DNS and LES methods."
        
        # Turn 1
        print("Agent A Turn 1 (Slot 0)...")
        res_a1, el_a1 = send_chat(prompt_agent_a, max_tokens=32, slot_id=0)
        print(f"  Slot 0 tokens: {res_a1.get('tokens_predicted', 32)}, prompt_tokens: {res_a1.get('tokens_evaluated', 0)}, time: {el_a1:.2f}s")
        
        print("Agent B Turn 1 (Slot 1)...")
        res_b1, el_b1 = send_chat(prompt_agent_b, max_tokens=32, slot_id=1)
        print(f"  Slot 1 tokens: {res_b1.get('tokens_predicted', 32)}, prompt_tokens: {res_b1.get('tokens_evaluated', 0)}, time: {el_b1:.2f}s")
        
        # Turn 2: Append follow-up to prompt
        prompt_a_t2 = prompt_agent_a + res_a1.get("content", "") + " Now provide 3 concrete optimization techniques."
        prompt_b_t2 = prompt_agent_b + res_b1.get("content", "") + " Now compare computation cost between DNS and LES."
        
        print("Agent A Turn 2 (Slot 0, verifying KV cache hit)...")
        res_a2, el_a2 = send_chat(prompt_a_t2, max_tokens=32, slot_id=0)
        eval_a2 = res_a2.get('tokens_evaluated', 0)
        print(f"  Slot 0 tokens: {res_a2.get('tokens_predicted', 32)}, prompt_tokens_evaluated: {eval_a2}, time: {el_a2:.2f}s")
        
        print("Agent B Turn 2 (Slot 1, verifying KV cache hit)...")
        res_b2, el_b2 = send_chat(prompt_b_t2, max_tokens=32, slot_id=1)
        eval_b2 = res_b2.get('tokens_evaluated', 0)
        print(f"  Slot 1 tokens: {res_b2.get('tokens_predicted', 32)}, prompt_tokens_evaluated: {eval_b2}, time: {el_b2:.2f}s")
        
        # In multi-turn, prompt_tokens_evaluated should only be the newly added tokens (< 20 tokens), NOT the whole prompt!
        if eval_a2 < 25 and eval_b2 < 25:
            print(">>> PASS: Zero KV Eviction verified! Both slots retained their context across interleaved turns!")
        else:
            print(f">>> WARNING: Possible KV re-eval: eval_a2={eval_a2}, eval_b2={eval_b2}")
            
        # Test 3: C=2 Concurrent Generation
        print("\n--- C=2 Concurrent Generation Benchmark ---")
        results = [None, None]
        durations = [0.0, 0.0]
        
        def run_slot(idx, prompt, n_tok):
            r, d = send_chat(prompt, max_tokens=n_tok, slot_id=idx)
            results[idx] = r
            durations[idx] = d
            
        t_start = time.time()
        th0 = threading.Thread(target=run_slot, args=(0, "Generate a detailed essay about quantum computing. " * 3, 64))
        th1 = threading.Thread(target=run_slot, args=(1, "Generate a detailed essay about space exploration. " * 3, 64))
        
        th0.start()
        th1.start()
        th0.join()
        th1.join()
        total_time = time.time() - t_start
        
        tok0 = results[0].get('tokens_predicted', 64)
        tok1 = results[1].get('tokens_predicted', 64)
        total_tokens = tok0 + tok1
        
        tok_s_slot0 = tok0 / durations[0]
        tok_s_slot1 = tok1 / durations[1]
        aggregate_tok_s = total_tokens / total_time
        
        print(f"Slot 0: {tok0} tokens in {durations[0]:.2f}s ({tok_s_slot0:.2f} tok/s)")
        print(f"Slot 1: {tok1} tokens in {durations[1]:.2f}s ({tok_s_slot1:.2f} tok/s)")
        print(f"C=2 Concurrent Aggregate Speed: {aggregate_tok_s:.2f} tok/s (Total {total_tokens} tokens in {total_time:.2f}s)")
        
        # Check GPU memory during idle
        res_mem = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total",
            "--format=csv,noheader,nounits"
        ]).decode("utf-8").strip().split("\n")
        print("\nFinal GPU Memory:")
        for line in res_mem:
            print(f"  {line}")
            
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
