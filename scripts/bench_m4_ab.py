#!/usr/bin/env python3
"""
scripts/bench_m4_ab.py
Milestone 4 の DSpark ON/OFF を同一条件で比較する A/B ハーネス。

- N_gpu（既定 240）, -c 204800 -np 2, CUSTOM_FORWARD=1, output_split=1 を固定
- coding_512 / math_512 を C=1 で順次実行
- 応答 timings、draft 受理統計、DS41 ログ印、VRAM 使用量を記録

使い方:
  python3 scripts/bench_m4_ab.py --dspark 0 --tag off
  python3 scripts/bench_m4_ab.py --dspark 1 --tag on
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "models/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"
DSPARK = "models/UD-IQ1_M/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
SERVER = "third_party/llama.cpp/build/bin/llama-server"


def post(url, payload, timeout=600):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read().decode())
    return res, time.time() - t0


def chat(base, prompt, n, slot=0):
    msgs = []
    if prompt.get("system_prompt"):
        msgs.append({"role": "system", "content": prompt["system_prompt"]})
    msgs.append({"role": "user", "content": prompt["user_prompt"]})
    payload = {
        "messages": msgs,
        "max_tokens": n,
        "temperature": 0.0,
        "seed": 42,
        "ignore_eos": True,
        "id_slot": slot,
    }
    return post(base + "/v1/chat/completions", payload)


def gpu_memory():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.free",
         "--format=csv,noheader,nounits"]
    ).decode()
    rows = []
    for line in out.strip().splitlines():
        idx, used, free = [x.strip() for x in line.split(",")]
        rows.append({"index": int(idx), "used_mib": int(used), "free_mib": int(free)})
    return rows


def parse_segment(seg):
    def nums(pattern):
        return [float(x) for x in re.findall(pattern, seg)]

    acc = nums(r"draft acceptance = ([0-9.]+)")
    mean_len = nums(r"mean len =\s*([0-9.]+)")
    dur = re.findall(r"dur\(b,g,a\) = ([0-9.]+), ([0-9.]+), ([0-9.]+) ms", seg)
    calls = re.findall(r"#calls\(b,g,a\) =\s*(\d+)\s+(\d+)\s+(\d+)", seg)
    per_pos = re.findall(r"acc per pos = \(([^)]*)\)", seg)
    return {
        "spec_custom_lines": len(re.findall(r"\[DS41-SPEC-CUSTOM\]", seg)),
        "spec_custom_graph_hits": len(re.findall(r"\[DS41-SPEC-CUSTOM\].*graph=1", seg)),
        "dspark_bypass": len(re.findall(r"\[DS41-DSPARK\].*bypassed", seg)),
        "draft_acceptance": acc[-1] if acc else None,
        "mean_accepted_len": mean_len[-1] if mean_len else None,
        "dur_bga_ms": [list(map(float, x)) for x in dur],
        "calls_bga": [list(map(int, x)) for x in calls],
        "acc_per_pos": per_pos[-1] if per_pos else None,
    }


def run_eval(base, tag):
    gate = f"benchmarks/results/m4_ab_eval_{tag}.json"
    cand = f"benchmarks/results/m4_ab_cand_{tag}.json"
    cmd = [
        sys.executable, "scripts/eval_step2_3.py",
        "--mode", "eval-cand",
        "--url", base,
        "--ref-file", "benchmarks/results/ref_teacher_forced_64tok_pure.json",
        "--cand-file", cand,
        "--gate-out", gate,
    ]
    print(f"running quality eval: {tag}", flush=True)
    rc = subprocess.run(cmd).returncode
    return {"gate": gate, "cand": cand, "rc": rc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dspark", type=int, choices=(0, 1), required=True)
    ap.add_argument("--custom", type=int, choices=(0, 1), default=1)
    ap.add_argument("--skip-cpu", type=int, choices=(0, 1), default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompts", default="coding_512,math_512")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--ctx", type=int, default=204800)
    ap.add_argument("--np", type=int, default=2)
    ap.add_argument("--gpu-exp", type=int, default=240)
    ap.add_argument("--p-min", type=float, default=0.0)
    ap.add_argument("--n-max", type=int, default=3)
    ap.add_argument("--profile", type=int, default=0)
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)

    placement = f"models/UD-IQ1_M/ds41_expert_placement_{args.gpu_exp}.json"
    for path in (MODEL, placement):
        if not os.path.isfile(path):
            print(f"ERROR: missing {path}", file=sys.stderr)
            return 1
    if args.dspark and not os.path.isfile(DSPARK):
        print(f"ERROR: missing {DSPARK}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env.update({
        "DS41_GPU_EXPERTS": str(args.gpu_exp),
        "DS41_THREADS": "32",
        "DS41_CPU_QTYPE": "none",
        "DS41_MAX_CPU_EXPS_GB": "95",
        "DS41_EXPERT_PLACEMENT": placement,
        "DS41_CUSTOM_FORWARD": str(args.custom),
        "DS41_SKIP_CPU": str(args.skip_cpu),
        "DS41_CUSTOM_GRAPH": "1",
        "DS41_PROFILE": str(args.profile),
        "DS41_CUSTOM_PROFILE": str(args.profile),
    })

    inner_cmd = [
        "numactl", "--interleave=all", SERVER,
        "-m", MODEL,
        "-dev", "CUDA0,CUDA1", "-sm", "tensor", "-ts", "40,48", "-ngl", "99",
        "-ot", "per_layer_token_embd\\.weight=CPU",
        "-t", "8", "--poll", "0", "-lm", "mmap", "-lzm", "on",
        "-c", str(args.ctx), "-np", str(args.np), "-b", "16", "-ub", "8",
        "-fa", "on", "--host", "127.0.0.1", "--port", str(args.port), "-v",
    ]
    if args.dspark:
        inner_cmd += [
            "-md", DSPARK, "-ngld", "99", "-devd", "CUDA2",
            "--spec-type", "draft-dspark", "--spec-draft-n-max", str(args.n_max),
        ]
        if args.p_min > 0.0:
            inner_cmd += ["--spec-draft-p-min", f"{args.p_min:.2f}"]

    cmd = [
        "bash", "-c",
        "source scripts/setup_env.sh && exec " + " ".join(shlex.quote(x) for x in inner_cmd),
    ]

    os.makedirs("logs", exist_ok=True)
    os.makedirs("benchmarks/results", exist_ok=True)
    log_path = f"logs/m4_ab_{args.tag}.log"
    out_path = f"benchmarks/results/m4_ab_{args.tag}.json"
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{args.port}"
    result = {"args": vars(args), "runs": [], "vram": {}}

    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 900:
            if proc.poll() is not None:
                print("SERVER EXITED during load", proc.returncode, file=sys.stderr)
                return 1
            try:
                with urllib.request.urlopen(base + "/health", timeout=1) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(1)
        if not ready:
            print("ERROR: server did not become healthy", file=sys.stderr)
            return 1

        result["vram"]["after_load"] = gpu_memory()
        warm = {"system_prompt": "", "user_prompt": "Hello, describe python."}
        for _ in range(2):
            chat(base, warm, 16)
        time.sleep(1)
        if args.eval:
            result["eval_before"] = run_eval(base, f"{args.tag}_before")

        for name in args.prompts.split(","):
            prompt = json.load(open(f"benchmarks/prompts/{name}.json"))
            for rep in range(args.reps):
                lf.flush()
                off = os.path.getsize(log_path)
                res, wall = chat(base, prompt, args.n)
                tm = res.get("timings", {})
                lf.flush()
                with open(log_path, errors="ignore") as f:
                    f.seek(off)
                    seg = f.read()
                rec = {
                    "prompt": name,
                    "rep": rep,
                    "wall_s": round(wall, 3),
                    "decode_tps": tm.get("predicted_per_second"),
                    "ms_per_tok": tm.get("predicted_per_token_ms"),
                    "predicted_n": tm.get("predicted_n"),
                    "prompt_n": tm.get("prompt_n"),
                    "prompt_ms": tm.get("prompt_ms"),
                    "prompt_tps": tm.get("prompt_per_second"),
                    "draft_n": tm.get("draft_n"),
                    "draft_n_accepted": tm.get("draft_n_accepted"),
                }
                rec.update(parse_segment(seg))
                rec["vram"] = gpu_memory()
                result["runs"].append(rec)
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                time.sleep(0.5)
        if args.eval:
            result["eval_after"] = run_eval(base, f"{args.tag}_after")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        lf.close()

    with open(log_path, errors="ignore") as f:
        text = f.read()
    result["log_summary"] = {
        "spec_custom_total": text.count("[DS41-SPEC-CUSTOM]"),
        "spec_custom_graph1_total": len(re.findall(r"\[DS41-SPEC-CUSTOM\].*graph=1", text)),
        "dspark_bypass_total": len(re.findall(r"\[DS41-DSPARK\].*bypassed", text)),
        "dspark_enabled_total": len(re.findall(r"\[DS41-DSPARK\].*enabled", text)),
    }

    with open(out_path, "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(f"server log: {log_path}")
    print(f"result    : {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
