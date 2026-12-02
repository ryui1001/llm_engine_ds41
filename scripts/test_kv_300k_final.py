import os
import sys
import time
import subprocess
import urllib.request

PORT = 8093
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

def test_run(gpu_exp, ctx_size, np=2, qtype_kv=None, ts="40,48"):
    print(f"\n=======================================================")
    print(f"Testing DS41_GPU_EXPERTS={gpu_exp} -c {ctx_size} -np {np} (slot: {ctx_size//np}) kv={qtype_kv or 'f16'} ts={ts}")
    print(f"=======================================================")
    
    env = os.environ.copy()
    env["DS41_CUSTOM_FORWARD"] = "1"
    env["DS41_GPU_EXPERTS"] = str(gpu_exp)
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
        
    log_file = f"logs/bench_kv_exp{gpu_exp}_c{ctx_size}_{qtype_kv or 'f16'}.log"
    os.makedirs("logs", exist_ok=True)
    f_log = open(log_file, "w")
    
    proc = subprocess.Popen(cmd, stdout=f_log, stderr=subprocess.STDOUT, env=env)
    ready = False
    try:
        start = time.time()
        while time.time() - start < 180:
            if proc.poll() is not None:
                print(f"FAILED! Returncode={proc.returncode}")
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
            print("SUCCESS! Server is READY!")
            mem = get_gpu_memory()
            for idx, g in mem.items():
                print(f"  GPU {idx} ({g['name']}): {g['used']} MiB / {g['total']} MiB ({g['total'] - g['used']} MiB free)")
        else:
            print(f"Failed to become ready.")
            
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        f_log.close()
    return ready

if __name__ == "__main__":
    # Test 307200 (153.6K x 2 slots = 300K) with FP16
    ok_f16 = test_run(gpu_exp=224, ctx_size=307200, np=2, qtype_kv=None, ts="40,48")
    # Also test with q8_0 KV
    ok_q8 = test_run(gpu_exp=224, ctx_size=307200, np=2, qtype_kv="q8_0", ts="40,48")
