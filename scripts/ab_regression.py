#!/usr/bin/env python3
"""
scripts/ab_regression.py
Milestone 2 後の CPU 露出退行 切り分け用 A/B ハーネス（同一バイナリ・同一プロンプト）。

使い方:
  python3 scripts/ab_regression.py --custom 0 --profile 0 --tag a0 [--gpu-exp 256] [--ctx 8192]
                                   [--np 1] [--kv f16|q8_0] [--prompts coding_512,math_512]
                                   [--skip-cpu 0] [--c2]
サーバーを 1 回起動し、ウォームアップ後に各プロンプトを max_tokens=128 で順次計測する。
--c2 を付けると各プロンプトを 2 本同時投入する（-np 2 が必要）。
"""
import argparse, json, os, re, subprocess, sys, threading, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
PLACEMENT = "models/UD-IQ1_M/ds41_expert_placement_256.json"
SERVER = "./third_party/llama.cpp/build/bin/llama-server"


def post(url, payload, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read().decode())
    return res, time.time() - t0


def chat(base, prompt, n, slot=None):
    msgs = []
    if prompt.get("system_prompt"):
        msgs.append({"role": "system", "content": prompt["system_prompt"]})
    msgs.append({"role": "user", "content": prompt["user_prompt"]})
    p = {"messages": msgs, "max_tokens": n, "temperature": 0.0, "ignore_eos": True}
    if slot is not None:
        p["id_slot"] = slot
    return post(base + "/v1/chat/completions", p)


def parse_prof(txt):
    cpu = [float(x) for x in re.findall(r"cpu_ms=([\d.]+)", txt)]
    wait = [float(x) for x in re.findall(r"gpu_wait_ms=([\d.]+)", txt)]
    exps = [int(x) for x in re.findall(r"cpu_experts=(\d+)", txt)]
    f = lambda a: sum(a) / len(a) if a else float("nan")
    return dict(n=len(cpu), cpu_ms=f(cpu), gpu_wait_ms=f(wait), cpu_experts=f(exps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom", type=int, default=1)
    ap.add_argument("--profile", type=int, default=0)
    ap.add_argument("--skip-cpu", type=int, default=0)
    ap.add_argument("--gpu-exp", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--np", type=int, default=1)
    ap.add_argument("--kv", default="f16")
    ap.add_argument("--ts", default="40,48")
    ap.add_argument("--prompts", default="coding_512,math_512")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--c2", action="store_true")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--tag", default="ab")
    a = ap.parse_args()
    os.chdir(ROOT)
    base = f"http://127.0.0.1:{a.port}"
    env = os.environ.copy()
    env.update({
        "DS41_CUSTOM_FORWARD": str(a.custom), "DS41_SKIP_CPU": str(a.skip_cpu),
        "DS41_GPU_EXPERTS": str(a.gpu_exp), "DS41_THREADS": "32", "DS41_CPU_QTYPE": "none",
        "DS41_EXPERT_PLACEMENT": PLACEMENT, "DS41_CUSTOM_PROFILE": "0", "DS41_PROFILE": str(a.profile),
    })
    cmd = ["numactl", "--interleave=all", SERVER, "-m", MODEL, "--port", str(a.port),
           "-dev", "CUDA0,CUDA1", "-sm", "tensor", "-ts", a.ts, "-ngl", "99",
           "-ot", "per_layer_token_embd\\.weight=CPU", "-t", "8", "--poll", "0",
           "-lm", "mmap", "-lzm", "on", "-c", str(a.ctx), "-np", str(a.np), "-fa", "on"]
    if a.kv != "f16":
        cmd += ["-ctk", a.kv, "-ctv", a.kv]
    os.makedirs("logs", exist_ok=True)
    logp = f"logs/ab_{a.tag}.log"
    lf = open(logp, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    out = {"args": vars(a), "runs": []}
    try:
        t0 = time.time()
        while time.time() - t0 < 300:
            if proc.poll() is not None:
                print("SERVER EXITED", proc.returncode); return 1
            try:
                with urllib.request.urlopen(base + "/health", timeout=1) as r:
                    if r.status == 200: break
            except Exception:
                time.sleep(1)
        # ウォームアップ（Graph キャプチャ・Engram ウォーム）
        warm = {"system_prompt": "", "user_prompt": "Hello, describe python."}
        for _ in range(2):
            chat(base, warm, 16)
        time.sleep(1)
        for name in a.prompts.split(","):
            pr = json.load(open(f"benchmarks/prompts/{name}.json"))
            lf.flush()
            off = os.path.getsize(logp)
            if a.c2:
                res = [None, None]
                def w(i):
                    res[i] = chat(base, pr, a.n, slot=i)
                ts = [threading.Thread(target=w, args=(i,)) for i in range(2)]
                t1 = time.time()
                [t.start() for t in ts]; [t.join() for t in ts]
                wall = time.time() - t1
                toks = [r[0]["timings"]["predicted_n"] for r in res]
                per = [r[0]["timings"]["predicted_per_second"] for r in res]
                rec = {"prompt": name, "mode": "C2", "per_slot_tps": per, "sum_tps_timings": sum(per),
                       "agg_tps_wall": sum(toks) / wall}
            else:
                r, el = chat(base, pr, a.n)
                tm = r["timings"]
                rec = {"prompt": name, "mode": "C1", "decode_tps": tm["predicted_per_second"],
                       "ms_per_tok": tm["predicted_per_token_ms"], "n": tm["predicted_n"],
                       "prompt_n": tm["prompt_n"], "prompt_ms": tm["prompt_ms"]}
            time.sleep(0.5)
            lf.flush()
            seg = open(logp, errors="ignore").read()
            seg = seg.encode(errors="ignore")[off:].decode(errors="ignore")
            if a.profile:
                rec["prof"] = parse_prof(seg)
            try:
                rec["vram_used_mib"] = [int(x) for x in subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().split()]
            except Exception:
                pass
            out["runs"].append(rec)
            print(json.dumps(rec), flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
        lf.close()
    json.dump(out, open(f"benchmarks/results/ab_{a.tag}.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
