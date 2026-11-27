# scripts/download_model.py
import os
import sys
import time
import urllib.request
import subprocess
from pathlib import Path

REPO_ID = "unsloth/DeepSeek-V4.1-Flash-1017-GGUF"
BASE_URL = f"https://huggingface.co/{REPO_ID}/resolve/main"

TARGET_DIR = Path("/home/inui/デスクトップ/interests/local_llm/local-engine_ds41/models/UD-IQ1_M")
LOCAL_DSPARK_SRC = Path("/home/inui/デスクトップ/interests/local_llm/downloads/deepseek-v41-unsloth-iq2-xxs/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf")

# Target Shards: 00001 through 00005 (00005 contains Engram IQ4_NL)
SHARDS = [
    ("DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf", 6400000),      # ~6.4 MB
    ("DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00002-of-00005.gguf", 49700000000),  # ~49.7 GB
    ("DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00003-of-00005.gguf", 49200000000),  # ~49.3 GB
    ("DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00004-of-00005.gguf", 40800000000),  # ~40.8 GB
    ("DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00005-of-00005.gguf", 110600000000), # ~110.6 GB (Engram IQ4_NL)
]

def check_disk_space():
    stat = os.statvfs(TARGET_DIR.parent)
    free_bytes = stat.f_bavail * stat.f_frsize
    free_gb = free_bytes / (1024**3)
    return free_gb

def download_file_with_resume(url: str, dest_path: Path, expected_min_size: int):
    print(f"\nTarget: {dest_path.name}")
    print(f"URL: {url}")
    
    if dest_path.exists():
        current_size = dest_path.stat().st_size
        if current_size >= expected_min_size:
            print(f"File already downloaded and size matches ({current_size / 1e9:.2f} GB). Verifying GGUF header...")
            with open(dest_path, "rb") as f:
                magic = f.read(4)
                if magic == b"GGUF":
                    print("GGUF Header VALID.")
                    return
                else:
                    print(f"Warning: Magic header is {magic}, not GGUF! Re-downloading...")
        else:
            print(f"Resuming download from byte {current_size} ({current_size / 1e9:.2f} GB)...")

    # Use curl with resume flag -C -
    cmd = [
        "curl", "-L", "-C", "-",
        "--retry", "5",
        "--retry-delay", "3",
        "-o", str(dest_path),
        url
    ]
    
    t0 = time.time()
    proc = subprocess.run(cmd)
    t1 = time.time()
    
    if proc.returncode != 0:
        raise RuntimeError(f"Curl failed with returncode {proc.returncode}")
        
    final_size = dest_path.stat().st_size
    print(f"Downloaded {final_size / 1e9:.2f} GB in {t1 - t0:.1f} s")
    
    # Verify header
    with open(dest_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Corrupt download: Expected b'GGUF', got {magic}")
    print("Verification: GGUF magic header OK.")

def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    
    print("============================================================")
    print("=== DeepSeek-V4.1-Flash (UD-IQ1_M) Downloader & Verifier ===")
    print("============================================================")
    
    free_gb_start = check_disk_space()
    print(f"Current Available Disk Space: {free_gb_start:.2f} GB")
    
    if free_gb_start < 260.0:
        print(f"ERROR: Available disk space ({free_gb_start:.2f} GB) is below safety margin (260 GB). Aborting.")
        sys.exit(1)

    # 1. Setup DSpark Drafter via hardlink/symlink
    dspark_dest = TARGET_DIR / "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
    if not dspark_dest.exists():
        if LOCAL_DSPARK_SRC.exists():
            print(f"Linking local DSpark Q8_0 drafter from {LOCAL_DSPARK_SRC}...")
            try:
                os.link(LOCAL_DSPARK_SRC, dspark_dest) # Hardlink (0 extra bytes)
                print("Hardlink created successfully.")
            except Exception:
                os.symlink(LOCAL_DSPARK_SRC, dspark_dest)
                print("Symlink created successfully.")
        else:
            print("Local DSpark not found. Will download from HuggingFace...")
            dspark_url = f"{BASE_URL}/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
            download_file_with_resume(dspark_url, dspark_dest, 7900000000)
    else:
        print("DSpark Q8_0 drafter already present in target dir.")

    # 2. Download Shards 00001 through 00005
    for shard_name, min_size in SHARDS:
        url = f"{BASE_URL}/UD-IQ1_M/{shard_name}"
        dest = TARGET_DIR / shard_name
        
        free_before = check_disk_space()
        print(f"\n[Disk Check] Free space before {shard_name}: {free_before:.2f} GB")
        if free_before < 120.0 and "00005" in shard_name:
            print("WARNING: Disk space getting tight for shard 5 (110 GB needed).")
            
        download_file_with_resume(url, dest, min_size)

    free_gb_end = check_disk_space()
    print("\n============================================================")
    print("=== All Shards & DSpark Downloaded & Verified Successfully ===")
    print(f"Final Available Disk Space: {free_gb_end:.2f} GB")
    print("Files in target directory:")
    for f in sorted(TARGET_DIR.glob("*.gguf")):
        print(f"  {f.name}: {f.stat().st_size / 1e9:.2f} GB")
    print("============================================================")

if __name__ == "__main__":
    main()
