# scripts/generate_prompts.py
import json
import os

PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "prompts")
os.makedirs(PROMPTS_DIR, exist_ok=True)

# 1. Coding Tasks
CODING_BASE_512 = (
    "You are an expert systems programmer. Implement a thread-safe, lock-free ring buffer (circular queue) "
    "in modern C++20 using std::atomic. The ring buffer should support single-producer single-consumer (SPSC) "
    "operations with push() and pop() methods. Include memory ordering semantics (acquire-release) "
    "and proper cache-line padding to prevent false sharing. Provide a clean, robust implementation with brief comments."
)

# 2. Math & Reasoning Tasks
MATH_BASE_512 = (
    "A standard deck of 52 playing cards is thoroughly shuffled. Cards are dealt one by one without replacement. "
    "Let X be the number of cards dealt up to and including the first Ace, and let Y be the number of cards dealt "
    "up to and including the second Ace. Compute the exact expected values E[X] and E[Y], the variance Var(X), "
    "and the covariance Cov(X, Y). Show your step-by-step mathematical reasoning clearly."
)

# 3. Japanese Summary & Structured Output Tasks
SUMMARY_BASE_512 = (
    "以下の架空の次世代分散データベースシステム『AetherDB』のアーキテクチャ概要を精読し、"
    "1. アーキテクチャの中核となる革新技術（3点）\n"
    "2. トランザクション分離レベルと障害耐性メカニズム\n"
    "3. 従来の分散データベース（Spanner / CockroachDB 等）に対する優位性と技術的トレードオフ\n"
    "を日本語で箇条書きかつ厳密に要約し、最後に指定の JSON スキーマで構造化出力してください。\n\n"
    "【AetherDB 技術仕様抜粋】\n"
    "AetherDB は、RDMA (Remote Direct Memory Access) と CXL 3.0 メモリプーリングを前提に設計された超低遅延分散トランザクションエンジンである。"
    "従来の 2相コミット (2PC) のボトルネックを解消するため、論理クロックとハードウェア分散タイムスタンプ（Time-of-Flight 同期）を融合した "
    "Non-Blocking Hybrid Concurrency Control (NB-HCC) を採用している。ストレージ層は LSM-tree と Bw-tree のハイブリッド構造を持ち、"
    "NVMe-oF 上で 3重レプリケーションをゼロコピー転送で維持する。障害検出は Gossip プロトコルと eBPF によるカーネル内高速ハートビートを併用し、"
    "フェイルオーバー時間は 50ms 未満を達成している。"
)

def make_expanded_text(base: str, target_tokens: int, filler_type: str) -> str:
    # 1 token roughly 3-4 chars for English, 1-2 chars for Japanese/Code
    chars_needed = target_tokens * 3.5
    if len(base) >= chars_needed:
        return base
    
    if filler_type == "code":
        context_block = """
// --- Background Context & Existing Infrastructure ---
namespace aether::runtime {
    template <typename T>
    struct AlignedNode {
        alignas(64) std::atomic<size_t> head{0};
        alignas(64) std::atomic<size_t> tail{0};
        alignas(64) T storage[1024];
        
        bool try_enqueue(const T& item) {
            size_t current_tail = tail.load(std::memory_order_relaxed);
            size_t next_tail = (current_tail + 1) & 1023;
            if (next_tail == head.load(std::memory_order_acquire)) return false;
            storage[current_tail] = item;
            tail.store(next_tail, std::memory_order_release);
            return true;
        }
        
        bool try_dequeue(T& result) {
            size_t current_head = head.load(std::memory_order_relaxed);
            if (current_head == tail.load(std::memory_order_acquire)) return false;
            result = storage[current_head];
            head.store((current_head + 1) & 1023, std::memory_order_release);
            return true;
        }
    };
}
"""
    elif filler_type == "math":
        context_block = """
[Mathematical Lemma & Preceding Definitions]
Definition 4.1: Let Omega be the discrete probability space of permutations of {1, ..., n}.
Let A_1, A_2, ..., A_k be distinct markers randomly distributed in the sequence of length n.
By symmetry of exchangeable random variables, the k markers divide the remaining n-k elements into k+1 intervals.
Let I_j denote the length of the j-th interval. By standard symmetry arguments, E[I_j] = (n-k)/(k+1).
Furthermore, for any pair j != m, the joint distribution of (I_j, I_m) satisfies the Dirichlet-multinomial symmetry.
"""
    else: # summary / japanese
        context_block = """
【追加仕様文書：AetherDB 分散コンセンサスおよびストレージエンジン詳細】
セクション 4.2: RDMA ベースの非同期複製プロトコル
ノード間のレプリケーションログは、カーネルを介さずにユーザー空間から NIC の RDMA Write-Immediate 命令を用いて直接リモートメモリバッファへ書き込まれる。
これにより、従来の TCP/IP スタックで不可避であったコンテキストスイッチおよびバッファコピーのオーバーヘッドを完全に排除する。
また、コンセンサスプロトコルは Paxos のリーダーレス変種を採用し、クライアントが直近のクォーラムノードへ直接コミット要求をブロードキャストする。
ネットワークパーティション発生時のスプリットブレイン対策として、ハードウェア BMC と連動したフェンシング機構を備える。
"""
    
    repeats = int(chars_needed // len(context_block)) + 1
    filler = (context_block * repeats)[:int(chars_needed - len(base) - 50)]
    return f"{base}\n\n{filler}\n\n[End of Context. Please answer the primary instructions above based on this context.]"

TASKS = [
    ("coding", CODING_BASE_512, "code", "Explain how you would extend this ring buffer to support multiple producers and multiple consumers (MPMC)."),
    ("math", MATH_BASE_512, "math", "Now suppose an extra joker card is added. How does the expected value E[X] change?"),
    ("summary", SUMMARY_BASE_512, "summary", "上記の要約に基づいて、AetherDB の障害復旧シナリオを想定した運用チェックリストを 5 つ提示してください。")
]

LENGTHS = [512, 4096, 16384, 32768]

for category, base_text, filler_type, followup in TASKS:
    for length in LENGTHS:
        fname = f"{category}_{length if length < 1000 else str(length//1024) + 'k'}.json"
        fpath = os.path.join(PROMPTS_DIR, fname)
        prompt_text = make_expanded_text(base_text, length, filler_type) if length > 512 else base_text
        
        data = {
            "name": f"{category}_{length if length < 1000 else str(length//1024) + 'k'}",
            "category": category,
            "approx_tokens": length,
            "system_prompt": (
                "You are an exceptionally capable AI assistant. Answer accurately and rigorously."
                if category != "summary" else
                "あなたは最高峰の技術アナリストAIです。正確かつ論理的に回答してください。"
            ),
            "user_prompt": prompt_text,
            "followup_prompt": followup,
            "reasoning_effort": 75 if category == "math" else None
        }
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Generated {fname} ({len(prompt_text)} chars)")

print("Prompt generation complete.")
