#!/usr/bin/env python3
"""
scripts/bench_kv_sweep.py
Milestone 2 Part 3: コンテキスト長 (32K .. 300K) における VRAM 収支・上限測定
"""

import os
import sys
import time
import subprocess
import signal
import urllib.request
import json

PORT = 8091
BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL_PATH = "models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT_JSON = "models/UD-IQ1_M/ds41_expert_placement_256.json"
SERVER_BIN = "./third_party/llama.cpp/build/bin/llama-server"

def get_gpu_memory():
    res = subprocess.check_output([
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total",
        "--format=csv,noheader,nounits"
    ]).decode("utf-8").strip().split("\n")
    gpus = {}
    for line in res:
        parts = [p.strip() for p in line.split(",")]
        idx = int(parts[0])
        gpus[idx] = {
            "name": parts[1],
            "used": int(parts[2]),
            "total": int(parts[3])
        }
    return gpus

def test_ctx_size(ctx_size, np=2, qtype_kv=None, ts="40,48"):
    print(f"\n=======================================================")
    print(f"Testing -c {ctx_size} -np {np} (per slot: {ctx_size // np}) kv={qtype_kv or 'f16'} ts={ts}")
    print(f"=======================================================")
    
    env = os.environ.copy()
    env["DS41_CUSTOM_FORWARD"] = "1"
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
        "-ts", ts,
        "-ngl", "99",
        "-ot", "per_layer_token_embd\\.weight=CPU",
        "-t", "8",
        "--poll", "0",
        "-lm", "mmap",
        "-lzm", "on",
        "-c", str(ctx_size),
        "-np", str(np),
        "-fa", "on"
    ]
    if qtype_kv:
        cmd.extend(["-ctk", qtype_kv, "-ctv", qtype_kv])
        
    log_file = f"logs/bench_kv_c{ctx_size}_{qtype_kv or 'f16'}.log"
    os.makedirs("logs", exist_ok=True)
    f_log = open(log_file, "w")
    
    proc = subprocess.Popen(cmd, stdout=f_log, stderr=subprocess.STDOUT, env=env)
    ready = False
    vram_alloc = {}
    try:
        start = time.time()
        while time.time() - start < 180:
            if proc.poll() is not None:
                print(f"FAILED to start! Process exited with code {proc.returncode}")
                break
            try:
                req = urllib.request.Request(f"{BASE_URL}/health")
                with urllib.request.urlopen(req, timeout=1) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1)
            
        if ready:
            print("Server is READY!")
            vram_alloc = get_gpu_memory()
            for idx, g in vram_alloc.items():
                print(f"  GPU {idx} ({g['name']}): {g['used']} MiB / {g['total']} MiB ({g['total'] - g['used']} MiB free)")
                
            # Quick decode test
            print("Sending test completion request...")
            req_data = json.dumps({
                "messages": [{"role": "user", "content": "Explain quantum computing in 10 words."}],
                "max_tokens": 10,
                "temperature": 0.0
            }).encode("utf-8")
            req = urllib.request.Request(f"{BASE_URL}/v1/chat/completions", data=req_data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                res_obj = json.loads(resp.read().decode("utf-8"))
                ans = res_obj["choices"][0]["message"]["content"]
                print(f"  Response: {ans.strip()}")
        else:
            print("Failed to become ready.")
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        f_log.close()
        
    return ready, vram_alloc

def main():
    results = []
    
    # Sweep configurations
    configs = [
        # (ctx_size, np, qtype_kv, ts)
        (32768,  2, None,   "40,48"),
        (65536,  2, None,   "40,48"),
        (131072, 2, None,   "40,48"),
        (153600, 2, None,   "40,48"),
        (153600, 2, "q8_0", "40,48"),
        (200000, 2, "q8_0", "36,52"),
        (307200, 2, "q8_0", "36,52"),
    ]
    
    for c, np, qk, ts in configs:
        ok, mem = test_ctx_size(c, np=np, qtype_kv=qk, ts=ts)
        results.append({
            "ctx_size": c,
            "np": np,
            "slot_size": c // np,
            "qtype_kv": qk or "f16",
            "ts": ts,
            "ok": ok,
            "mem": mem
        })
        time.sleep(2)
        
    print("\n================== SUMMARY ==================")
    for r in results:
        status = "PASSED" if r["ok"] else "FAILED (OOM)"
        gpu0_info = f"GPU0: {r['mem'].get(0, {}).get('used', '-')} MiB" if r["ok"] else "OOM"
        gpu1_info = f"GPU1: {r['mem'].get(1, {}).get('used', '-')} MiB" if r["ok"] else "OOM"
        gpu2_info = f"GPU2: {r['mem'].get(2, {}).get('used', '-')} MiB" if r["ok"] else "OOM"
        print(f"-c {r['ctx_size']} (slot: {r['slot_size']}) {r['qtype_kv']} ts={r['ts']}: {status} | {gpu0_info}, {gpu1_info}, {gpu2_info}")

if __name__ == "__main__":
    main()
