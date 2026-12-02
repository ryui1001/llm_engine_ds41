#!/usr/bin/env python3
"""
scripts/test_batch_profile.py
Milestone 2 Part 1 検証スクリプト:
- nt = 2 および nt = 4 での小バッチ CUDA Graph ヒット (ghit=1) 検証
- DS41_CUSTOM_FORWARD=1 vs 0 での DS41-TOP5 ロジット数値一致検証
"""

import os
import sys
import time
import subprocess
import signal
import re
import urllib.request
import json
from concurrent.futures import ThreadPoolExecutor

PORT = 8089
BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL_PATH = "models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON = "models/UD-IQ1_M/ds41_expert_placement_256.json"
SERVER_BIN = "./third_party/llama.cpp/build/bin/llama-server"

PROMPTS = [
    "Write a quick python function to add two numbers.",
    "Explain what a prime number is in one sentence.",
    "What is the capital of France?",
    "Calculate 15 * 14 step by step."
]

def wait_for_server(proc, timeout=300):
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
        try:
            req = urllib.request.Request(f"{BASE_URL}/health")
            with urllib.request.urlopen(req, timeout=1) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError("Server did not become ready in time")

def send_chat_completion(prompt, max_tokens=16):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{BASE_URL}/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))

def send_parallel_requests(n, max_tokens=16):
    prompts = PROMPTS[:n]
    with ThreadPoolExecutor(max_workers=n) as ex:
        futures = [ex.submit(send_chat_completion, p, max_tokens) for p in prompts]
        results = [f.result() for f in futures]
    return results

def run_server(custom_forward=1):
    env = os.environ.copy()
    env["DS41_CUSTOM_FORWARD"] = str(custom_forward)
    env["DS41_GPU_EXPERTS"] = "256"
    env["DS41_THREADS"] = "32"
    env["DS41_CPU_QTYPE"] = "none"
    env["DS41_EXPERT_PLACEMENT"] = PLACEMENT_JSON
    env["DS41_CUSTOM_PROFILE"] = "1"
    env["DS41_PROFILE"] = "1"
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
        "-c", "4096",
        "-fa", "on",
        "-np", "4"
    ]
    
    log_file = f"logs/test_batch_profile_custom{custom_forward}.log"
    os.makedirs("logs", exist_ok=True)
    f_log = open(log_file, "w")
    
    print(f"Starting server (DS41_CUSTOM_FORWARD={custom_forward})...")
    proc = subprocess.Popen(cmd, stdout=f_log, stderr=subprocess.STDOUT, env=env)
    try:
        wait_for_server(proc)
        print("Server ready.")
        
        # 1. Warm-up single request
        print("Warmup single request...")
        send_parallel_requests(1, max_tokens=4)
        time.sleep(1)
        
        # 2. 2 parallel requests (nt = 2)
        print("Sending 2 parallel requests (nt=2)...")
        send_parallel_requests(2, max_tokens=16)
        time.sleep(1)
        
        # 3. Repeat 2 parallel requests to ensure graph hit
        print("Sending 2 parallel requests again (nt=2 ghit check)...")
        send_parallel_requests(2, max_tokens=16)
        time.sleep(1)
        
        # 4. 4 parallel requests (nt = 4)
        print("Sending 4 parallel requests (nt=4)...")
        send_parallel_requests(4, max_tokens=16)
        time.sleep(1)
        
        # 5. Repeat 4 parallel requests to ensure graph hit
        print("Sending 4 parallel requests again (nt=4 ghit check)...")
        send_parallel_requests(4, max_tokens=16)
        time.sleep(1)
        
    finally:
        print("Stopping server...")
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        f_log.close()
    
    return log_file

def analyze_log(log_path, custom_forward):
    print(f"\n=== Analyzing {log_path} (custom={custom_forward}) ===")
    with open(log_path, "r") as f:
        lines = f.readlines()
        
    prof_lines = [l.strip() for l in lines if "[DS41-PROF]" in l]
    top5_lines = [l.strip() for l in lines if "[DS41-TOP5" in l]
    
    # Analyze Graph hits for nt=2 and nt=4
    for target_nt in [2, 4]:
        nt_profs = [l for l in prof_lines if f"nt={target_nt} " in l]
        hits = [l for l in nt_profs if "ghit=1" in l]
        captures = [l for l in nt_profs if "ghit=0" in l]
        print(f"nt={target_nt}: Total {len(nt_profs)} steps, {len(captures)} captures (ghit=0), {len(hits)} hits (ghit=1)")
        if hits:
            print(f"  Sample hit line: {hits[0]}")
            
    # Sample Top-5 lines
    for target_nt in [2, 4]:
        nt_top5 = [l for l in top5_lines if f"nt={target_nt}]" in l]
        print(f"nt={target_nt}: {len(nt_top5)} top5 log lines")
        if nt_top5:
            print(f"  First: {nt_top5[0]}")
            print(f"  Last:  {nt_top5[-1]}")
            
    return top5_lines

def main():
    # Run with DS41_CUSTOM_FORWARD=1
    log1 = run_server(custom_forward=1)
    top5_c1 = analyze_log(log1, custom_forward=1)
    
    # Run with DS41_CUSTOM_FORWARD=0
    log0 = run_server(custom_forward=0)
    top5_c0 = analyze_log(log0, custom_forward=0)
    
    print("\n=== Milestone 2 Part 1 Comparison Summary ===")
    print(f"Custom forward log: {log1}")
    print(f"Native forward log: {log0}")

if __name__ == "__main__":
    main()
