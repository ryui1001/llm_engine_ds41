#include "decode_engine.hpp"

#include "cpu_moe_avx2.hpp"
#include "decode_kernels.cuh"
#include "kv_cache_dsv4.hpp"
#include "p2p_allreduce.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <condition_variable>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ds41 {

const char * const kProfileSectionNames[kProfileSectionCount] = {
    "EMB", "ENG", "HC", "QKV", "COMP", "FA", "WO", "AR1",
    "MOE_GPU_GEMV", "MOE_GPU_TOP6", "MOE_GPU_HIDEQ", "MOE_GPU_GATE_UP", "MOE_GPU_MID_Q",
    "MOE_GPU_DOWN", "MOE_CPU", "SHEXP", "AR2", "OUT", "MOE_CPU_EXPOSURE"
};

namespace {

constexpr size_t kVocabSize = 129280;
constexpr size_t kEmbedding = 5120;
constexpr size_t kExpertFfn = 2304;
constexpr size_t kHeadDim = 512;
constexpr size_t kRawCells = 256;
constexpr size_t kWorkspaceLimit = 320ULL * 1024 * 1024;
constexpr size_t kExtraGpuReserve = 64ULL * 1024 * 1024;

size_t read_mem_available() {
    std::ifstream stream("/proc/meminfo");
    std::string line;
    while (std::getline(stream, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream values(line.substr(line.find(':') + 1));
            uint64_t kib = 0;
            values >> kib;
            return static_cast<size_t>(kib * 1024);
        }
    }
    return 0;
}

const GgufValue * find_required(const GgufLoader & loader, const std::string & key) {
    const auto * value = loader.find_key(key);
    if (value == nullptr) value = loader.find_key("deepseek41." + key);
    if (value == nullptr) throw std::runtime_error("missing GGUF key " + key);
    return value;
}

uint64_t required_u64(const GgufLoader & loader, const std::string & key) {
    return find_required(loader, key)->as_u64();
}

std::vector<uint32_t> required_array(const GgufLoader & loader, const std::string & key) {
    const auto * value = find_required(loader, key);
    const auto values = value->as_array_u64();
    std::vector<uint32_t> result;
    result.reserve(values.size());
    for (uint64_t entry : values) {
        if (entry > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("GGUF array value overflows " + key);
        }
        result.push_back(static_cast<uint32_t>(entry));
    }
    return result;
}

std::vector<uint64_t> required_u64_array(const GgufLoader & loader, const std::string & key) {
    return find_required(loader, key)->as_array_u64();
}

std::vector<int32_t> required_i32_array(const GgufLoader & loader, const std::string & key) {
    const auto * value = find_required(loader, key);
    if (!value->is_array || value->bytes.size() % sizeof(int32_t) != 0) {
        throw std::runtime_error("invalid int32 GGUF array " + key);
    }
    std::vector<int32_t> result(value->bytes.size() / sizeof(int32_t));
    std::memcpy(result.data(), value->bytes.data(), value->bytes.size());
    return result;
}

struct DeepSeek41Metadata {
    uint32_t layers = 40;
    uint32_t experts = 384;
    uint32_t expert_ffn = 2304;
    uint32_t embedding = 5120;
    uint32_t heads = 64;
    uint32_t head_dim = 512;
    uint32_t q_lora = 1280;
    uint32_t groups = 8;
    uint32_t indexer_heads = 32;
    uint32_t indexer_dim = 128;
    uint32_t indexer_topk = 512;
    uint32_t candidate_blocks = 2048;
    uint32_t candidate_block_size = 8;
    uint32_t sinkhorn_iterations = 20;
    float sinkhorn_eps = 1e-6f;
    float norm_eps = 1e-20f;
    RopeParams raw_rope;
    RopeParams compressed_rope;
    RopeParams indexer_rope;
    std::vector<uint32_t> kv_sources;
    std::vector<uint32_t> indexer_sources;
    std::vector<uint32_t> engram_layers;
    std::array<uint32_t, 40> compress_ratios{};
    std::vector<int32_t> engram_token_map;
    std::array<uint64_t, 8> engram_multipliers{};
    std::array<uint64_t, 48> engram_offsets{};
    std::array<uint64_t, 48> engram_primes{};
    uint32_t engram_pad = 2;
};

DeepSeek41Metadata read_metadata(const GgufLoader & loader) {
    const auto model = loader.model_metadata();
    DeepSeek41Metadata metadata;
    metadata.layers = model.layer_count;
    metadata.experts = model.expert_count;
    metadata.expert_ffn = model.expert_ffn;
    metadata.embedding = model.embedding_size;
    metadata.heads = static_cast<uint32_t>(required_u64(loader, "attention.head_count"));
    metadata.head_dim = static_cast<uint32_t>(required_u64(loader, "attention.key_length"));
    metadata.q_lora = static_cast<uint32_t>(required_u64(loader, "attention.q_lora_rank"));
    metadata.groups = static_cast<uint32_t>(required_u64(loader, "attention.output_group_count"));
    metadata.indexer_heads = static_cast<uint32_t>(required_u64(loader, "attention.indexer.head_count"));
    metadata.indexer_dim = static_cast<uint32_t>(required_u64(loader, "attention.indexer.key_length"));
    metadata.indexer_topk = static_cast<uint32_t>(required_u64(loader, "attention.indexer.top_k"));
    metadata.candidate_blocks = static_cast<uint32_t>(required_u64(loader, "attention.indexer.candidate_top_k_blocks"));
    metadata.candidate_block_size = static_cast<uint32_t>(required_u64(loader, "attention.indexer.candidate_block_size"));
    metadata.sinkhorn_iterations = static_cast<uint32_t>(required_u64(loader, "hyper_connection.sinkhorn_iterations"));
    metadata.sinkhorn_eps = static_cast<float>(find_required(loader, "hyper_connection.epsilon")->as_f64());
    metadata.norm_eps = static_cast<float>(find_required(loader, "attention.layer_norm_rms_epsilon")->as_f64());
    metadata.kv_sources = required_array(loader, "attention.kv_source_layers");
    metadata.indexer_sources = required_array(loader, "attention.indexer.source_layers");
    metadata.engram_layers = required_array(loader, "deepseek41.ple.layers");
    const auto ratios = required_array(loader, "attention.compress_ratios");
    for (uint32_t layer = 0; layer < 40; ++layer) {
        if (layer >= ratios.size()) throw std::runtime_error("compress_ratios is too short");
        metadata.compress_ratios[layer] = ratios[layer];
    }
    metadata.engram_token_map = required_i32_array(loader, "deepseek41.engram.token_map");
    const auto multipliers = required_u64_array(loader, "deepseek41.ple.layer_multipliers");
    const auto offsets = required_u64_array(loader, "deepseek41.ple.head_offsets");
    const auto primes = required_u64_array(loader, "deepseek41.ple.head_vocab_sizes");
    if (multipliers.size() != 8 || offsets.size() != 48 || primes.size() != 48) {
        throw std::runtime_error("unexpected Engram hash metadata");
    }
    for (size_t i = 0; i < metadata.engram_multipliers.size(); ++i) {
        metadata.engram_multipliers[i] = multipliers[i];
    }
    for (size_t i = 0; i < metadata.engram_offsets.size(); ++i) {
        metadata.engram_offsets[i] = offsets[i];
        metadata.engram_primes[i] = primes[i];
    }
    const uint32_t pad_token = static_cast<uint32_t>(required_u64(loader, "deepseek41.engram.pad_token_id"));
    metadata.engram_pad = pad_token < metadata.engram_token_map.size()
        ? static_cast<uint32_t>(metadata.engram_token_map[pad_token]) : 0;
    const uint32_t rope_dims = static_cast<uint32_t>(required_u64(loader, "rope.dimension_count"));
    const float rope_base = static_cast<float>(find_required(loader, "rope.freq_base")->as_f64());
    const float compressed_base = static_cast<float>(find_required(loader, "attention.compress_rope_freq_base")->as_f64());
    const float attn_factor = 1.0f / (1.0f + 0.1f * std::log(16.0f));
    metadata.raw_rope = {rope_dims, static_cast<uint32_t>(kHeadDim - rope_dims), rope_base, 1.0f, 0.0f,
                         1.0f, 0.0f, 0.0f, 0};
    metadata.compressed_rope = {rope_dims, static_cast<uint32_t>(kHeadDim - rope_dims), compressed_base,
                                1.0f / 16.0f, 1.0f, attn_factor, 32.0f, 1.0f, 65536};
    metadata.indexer_rope = {rope_dims, metadata.indexer_dim - rope_dims, compressed_base,
                             1.0f / 16.0f, 1.0f, attn_factor, 32.0f, 1.0f, 65536};
    if (metadata.layers != 40 || metadata.experts != 384 || metadata.expert_ffn != 2304 ||
        metadata.embedding != 5120 || metadata.head_dim != 512 || metadata.heads != 64) {
        throw std::runtime_error("unexpected DeepSeek-V4.1 model metadata");
    }
    return metadata;
}

struct BumpAllocator {
    uint8_t * base = nullptr;
    size_t used = 0;
    size_t capacity = kWorkspaceLimit;

    template <typename T>
    T * allocate(size_t count, size_t alignment = 256) {
        used = (used + alignment - 1) / alignment * alignment;
        if (count > std::numeric_limits<size_t>::max() / sizeof(T) ||
            used > capacity || count * sizeof(T) > capacity - used) {
            throw std::runtime_error("Decode workspace exceeds 320 MiB");
        }
        const uintptr_t address = reinterpret_cast<uintptr_t>(base) + used;
        used += count * sizeof(T);
        return reinterpret_cast<T *>(address);
    }
};

struct RankWorkspace {
    uint32_t * tokens = nullptr;
    int64_t * positions = nullptr;
    float * inp_l[2] = {nullptr, nullptr};
    float * pre_prev[2] = {nullptr, nullptr};
    float * embedding = nullptr;
    float * ones_hc = nullptr;
    float * residual = nullptr;
    float * flat = nullptr;
    float * cur = nullptr;
    float * qr = nullptr;
    float * q = nullptr;
    float * kv = nullptr;
    float * attention = nullptr;
    float * output_a = nullptr;
    float * attention_partial = nullptr;
    float * attention_reduced = nullptr;
    float * mixes[2] = {nullptr, nullptr};
    float * pre[2] = {nullptr, nullptr};
    float * post[2] = {nullptr, nullptr};
    float * comb[2] = {nullptr, nullptr};
    float * shared_gate = nullptr;
    float * shared_up = nullptr;
    float * shared_activation = nullptr;
    float * shared_partial = nullptr;
    float * router_logits = nullptr;
    float * router_probs = nullptr;
    int32_t * top_ids = nullptr;
    float * top_weights = nullptr;
    float * expert_gate = nullptr;
    float * expert_up = nullptr;
    float * expert_activation = nullptr;
    float * expert_down = nullptr;
    float * expert_weights = nullptr;
    float * moe_partial = nullptr;
    // デバイス MoE のエキスパート作業領域。nt<=8、top-6 スロット分を起動時に確保し、
    // cudaMallocAsync を毎レイヤー呼ばない。moe_act_q8k は 2304/256 = 9 ブロック。
    float * moe_act = nullptr;
    quant::block_q8_K * moe_act_q8k = nullptr;
    float * ffn_partial = nullptr;
    float * ffn_output = nullptr;
    float * cpu_partial = nullptr;
    __half * raw_gather = nullptr;
    float * raw_mask = nullptr;
    float * local_logits = nullptr;
    int32_t * timeout_flag = nullptr;
    float * engram_rows = nullptr;
    float * engram_output = nullptr;
    // 圧縮 IQ4_NL ブロックの GPU 側ステージング（2 エングラム層 x 8 トークン分）。
    uint8_t * engram_dev_blk = nullptr;
    float * compressor_u = nullptr;
    float * compressor_score = nullptr;
    float * compressor_raw = nullptr;
    float * compressor_normed = nullptr;
    float * index_key = nullptr;
    float * zero_512 = nullptr;
    __half * compressed_row = nullptr;
    uint8_t * compressor_valid = nullptr;
    int64_t * block_positions = nullptr;
    float * indexer_q = nullptr;
    float * indexer_w = nullptr;
    float * indexer_score = nullptr;
    float * indexer_mask = nullptr;
    int32_t * candidate_ids = nullptr;
    uint8_t * candidate_mask = nullptr;
    int32_t * topk_cache[8] = {nullptr};
    float * selected_k = nullptr;
    __half * combined_k = nullptr;
    float * combined_mask = nullptr;
    quant::block_q8_1 * q8_input = nullptr;
    size_t q8_input_blocks = 0;
    quant::block_q8_K * q8_k_input = nullptr;
    size_t q8_k_input_blocks = 0;

    void layout(BumpAllocator & allocator, uint32_t nt, uint32_t local_heads,
                uint32_t local_groups, size_t local_vocab,
                size_t score_capacity, size_t block_capacity) {
        tokens = allocator.allocate<uint32_t>(8);
        positions = allocator.allocate<int64_t>(8);
        for (auto & pointer : inp_l) pointer = allocator.allocate<float>(8 * 4 * kEmbedding);
        for (auto & pointer : pre_prev) pointer = allocator.allocate<float>(8 * 4);
        embedding = allocator.allocate<float>(8 * kEmbedding);
        ones_hc = allocator.allocate<float>(4 * kEmbedding);
        residual = allocator.allocate<float>(8 * 4 * kEmbedding);
        flat = allocator.allocate<float>(8 * 4 * kEmbedding);
        cur = allocator.allocate<float>(8 * kEmbedding);
        qr = allocator.allocate<float>(8 * 1280);
        q = allocator.allocate<float>(8 * 64 * kHeadDim);
        kv = allocator.allocate<float>(8 * kHeadDim);
        attention = allocator.allocate<float>(8 * 64 * kHeadDim);
        output_a = allocator.allocate<float>(8 * 1024 * 8);
        attention_partial = allocator.allocate<float>(8 * kEmbedding);
        attention_reduced = allocator.allocate<float>(8 * kEmbedding);
        for (auto & pointer : mixes) pointer = allocator.allocate<float>(8 * 24);
        for (auto & pointer : pre) pointer = allocator.allocate<float>(8 * 4);
        for (auto & pointer : post) pointer = allocator.allocate<float>(8 * 4);
        for (auto & pointer : comb) pointer = allocator.allocate<float>(8 * 16);
        shared_gate = allocator.allocate<float>(8 * 1280);
        shared_up = allocator.allocate<float>(8 * 1280);
        shared_activation = allocator.allocate<float>(8 * 1280);
        shared_partial = allocator.allocate<float>(8 * kEmbedding);
        router_logits = allocator.allocate<float>(8 * 384);
        router_probs = allocator.allocate<float>(8 * 384);
        top_ids = allocator.allocate<int32_t>(8 * 6);
        top_weights = allocator.allocate<float>(8 * 6);
        expert_gate = allocator.allocate<float>(8 * kExpertFfn);
        expert_up = allocator.allocate<float>(8 * kExpertFfn);
        expert_activation = allocator.allocate<float>(8 * kExpertFfn);
        expert_down = allocator.allocate<float>(8 * kEmbedding);
        expert_weights = allocator.allocate<float>(8);
        moe_partial = allocator.allocate<float>(8 * kEmbedding);
        moe_act = allocator.allocate<float>(8 * 6 * kExpertFfn);
        moe_act_q8k = allocator.allocate<quant::block_q8_K>(8 * 6 * (kExpertFfn / 256));
        ffn_partial = allocator.allocate<float>(8 * kEmbedding);
        ffn_output = allocator.allocate<float>(8 * kEmbedding);
        cpu_partial = allocator.allocate<float>(8 * kEmbedding);
        raw_gather = allocator.allocate<__half>(8 * kRawCells * kHeadDim);
        raw_mask = allocator.allocate<float>(kRawCells * 8);
        local_logits = allocator.allocate<float>(8 * local_vocab);
        timeout_flag = allocator.allocate<int32_t>(1);
        engram_rows = allocator.allocate<float>(2 * 8 * 6144);
        engram_output = allocator.allocate<float>(8 * 25600);
        // 2 層 x 8 tokens x 24 rows x 8 blocks x 18 bytes
        engram_dev_blk = allocator.allocate<uint8_t>(2 * 8 * 24 * 8 * sizeof(quant::block_iq4_nl));
        compressor_u = allocator.allocate<float>(8 * 512);
        compressor_score = allocator.allocate<float>(8 * 512);
        compressor_raw = allocator.allocate<float>(8 * 512);
        compressor_normed = allocator.allocate<float>(8 * 512);
        index_key = allocator.allocate<float>(8 * 128);
        zero_512 = allocator.allocate<float>(512);
        compressed_row = allocator.allocate<__half>(8 * 640);
        compressor_valid = allocator.allocate<uint8_t>(8);
        block_positions = allocator.allocate<int64_t>(8);
        indexer_q = allocator.allocate<float>(8 * 4096);
        indexer_w = allocator.allocate<float>(8 * 32);
        indexer_score = allocator.allocate<float>(score_capacity * 8);
        indexer_mask = allocator.allocate<float>(score_capacity * 8);
        candidate_ids = allocator.allocate<int32_t>(2048 * 8);
        candidate_mask = allocator.allocate<uint8_t>(block_capacity * 8);
        for (auto & pointer : topk_cache) pointer = allocator.allocate<int32_t>(512 * 8);
        selected_k = allocator.allocate<float>(8 * 512 * 512);
        combined_k = allocator.allocate<__half>(8 * 768 * 512);
        combined_mask = allocator.allocate<float>(768 * 8);
        // q8_1 は 非エキスパート重みの入力量子化用。nt 最大 8・n 最大 8192 に対し
        // 8 * 256 = 2048 ブロック必要なため、その容量を確保する。
        q8_input = allocator.allocate<quant::block_q8_1>((8192 / 32) * 8);
        q8_input_blocks = (8192 / 32) * 8;
        // デバイス MoE では ws.cur（5120 要素）× nt を明示的に q8_K 化するため、
        // nt=8 でも 20 * 8 ブロックを収容できる大きさにする。
        q8_k_input = allocator.allocate<quant::block_q8_K>((8192 / 256) * 8);
        q8_k_input_blocks = (8192 / 256) * 8;
        (void) nt;
        (void) local_heads;
        (void) local_groups;
    }
};

struct RankData {
    int rank = -1;
    cudaStream_t stream = nullptr;
    BumpAllocator allocator;
    RankWorkspace workspace;
    std::unique_ptr<P2pAllReduceRing> allreduce;
    // レイヤー内の同期 cudaMemcpy をなくすための pinned ステージング領域。
    // いずれも initialize で 1 回だけ確保し、以降はサイズ変更なしで再利用する。
    int32_t * pinned_top_ids = nullptr;          // nt * 6
    float * pinned_top_weights = nullptr;        // nt * 6
    float * pinned_cur = nullptr;                // nt * kEmbedding（CPU MoE 入力）
    float * pinned_expert_weights = nullptr;     // nt * 6（GPU エキスパート重み）
    float * pinned_ones = nullptr;               // 8（内容は常に 1.0f）
    std::string stage;
    uint32_t layer = 0;
    cudaGraph_t output_graph = nullptr;
    cudaGraphExec_t output_exec = nullptr;
    cudaStream_t graph_stream = nullptr;
    cudaStream_t active_stream = nullptr;
    // 40 層（token embedding → 40x layer → 出力ヘッド）を 1 つに束ねたグラフ。
    // ランクごとに独立してキャプチャする。キー（nt と層ごとの visible バケット）が
    // 変わると再キャプチャする。一度でも失敗したら layer_graph_failed を立て、
    // 以降は通常経路だけを使う（無限リトライしない）。
    cudaGraph_t layer_graph = nullptr;
    cudaGraphExec_t layer_exec = nullptr;
    bool layer_graph_failed = false;
    bool layer_graph_warm = false;   // 初回 forward はキャプチャせず暖機に使う
    uint32_t layer_graph_nt = 0;
    std::array<uint32_t, kLayerCount> layer_graph_buckets{};
    uint64_t layer_graph_captures = 0;
    const float * quantized_input_cache = nullptr;
    size_t quantized_n_cache = 0;
    uint32_t quantized_nt_cache = 0;
    uint8_t quantized_kind_cache = 0;
};

__global__ void repeat_embedding_kernel(const float * embedding, float * inp_l,
                                        size_t n, uint32_t nt) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<size_t>(nt) * 4 * n) return;
    const size_t token = index / (4 * n);
    const size_t stream = (index / n) % 4;
    const size_t dim = index % n;
    inp_l[index] = embedding[token * n + dim];
    (void) stream;
}

// 圧縮 KV 用のブロック位置をデバイス上で作る。ホストからの同期コピーを避けるため、
// 既に転送済みの ws.positions（position + token）から offset を引くだけにした。
__global__ void compute_block_positions_kernel(const int64_t * positions,
                                               int64_t * block_positions,
                                               uint32_t nt, int64_t offset) {
    const uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= nt) return;
    block_positions[token] = positions[token] - offset;
}

// 40 層グラフ用の indexer mask 初期化。グラフを再キャプチャせずに position が
// 進めるよう、可視範囲をホストではなくデバイス上の positions から求める。
//   [0, visible_token)   : 0.0f   （通常どおりスコアを加算する）
//   [visible_token, rows): -INFINITY（indexer_score のグリッドは rows 固定なので、
//                          余った行はスコアを -inf にして top-k から除外する）
// rows はキャプチャ時に 8 行単位で切り上げた上限（= グラフのキー）。
// nt>1 では先行 token の可視範囲が狭い（position は token ごとに異なる）ため、
// 可視範囲も token ごとに求めて [comp][token] のマスクを埋める。
__global__ void fill_indexer_mask_kernel(float * mask, const int64_t * positions,
                                         uint32_t nt, uint32_t ratio, uint32_t cells,
                                         uint32_t rows) {
    const size_t total = static_cast<size_t>(rows) * nt;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const uint32_t comp = static_cast<uint32_t>(index / nt);
        const uint32_t token = static_cast<uint32_t>(index % nt);
        const int64_t position = positions[token];
        uint32_t visible = ratio == 2
            ? static_cast<uint32_t>((position + 1) / 2)
            : static_cast<uint32_t>(position + 1);
        visible = visible < cells ? visible : cells;
        mask[static_cast<size_t>(comp) * nt + token] =
            comp < visible ? 0.0f : -INFINITY;
    }
}

// Layer 0 の ws.cur コピー。ws.inp_l[input_buffer] は [token][4 ストリーム][kEmbedding]
// の stride レイアウトで保持されるので、各 token の先頭ストリームのみを抽出する。
// （旧実装は先頭 nt*kEmbedding 要素を連続コピーしており、nt>1 で先行 token の
//  隣接ストリームまで混ざっていた）
__global__ void extract_first_stream_kernel(const float * input, float * output,
                                            size_t n, uint32_t nt) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<size_t>(nt) * n) return;
    const size_t token = index / n;
    const size_t dim = index % n;
    output[index] = input[token * 4 * n + dim];
}

const DeviceTensor * fixed(const ModelWeights & weights, uint32_t layer, uint32_t rank,
                           const std::string & name) {
    return weights.fixed_tensor(layer, rank, name);
}

DeviceTensor expert_descriptor(const TensorInfo & source, const ExpertRef & expert,
                               bool down, uint32_t rank) {
    DeviceTensor descriptor;
    descriptor.source = &source;
    descriptor.rank = rank;
    const auto padded_row = quant::padded_row_bytes(
        static_cast<quant::QuantType>(source.type), source.ne[0]);
    if (down) {
        descriptor.data = expert.device_down;
        descriptor.ne = {source.ne[0], source.ne[1], 1, 1};
        descriptor.row_bytes = padded_row;
        descriptor.nbytes = descriptor.row_bytes * static_cast<size_t>(source.ne[1]);
    } else {
        descriptor.data = expert.device_gate;
        descriptor.ne = {source.ne[0], source.ne[1], 1, 1};
        descriptor.row_bytes = padded_row;
        descriptor.nbytes = descriptor.row_bytes * static_cast<size_t>(source.ne[1]);
    }
    return descriptor;
}

} // namespace

struct RuntimeFlags {
    bool debug_shapes = false;
    bool dump_pos = false;
    bool dump_weight = false;
    bool dump_nt4 = false;
    bool force_fp32 = false;
    bool q8k_all = false;
    bool q8k_experts = false;
    bool device_moe = true;
    bool type_inventory = false;
    bool cpu_timing = false;
    bool inject_enabled = false;
    int32_t inject_layer = -1;
    std::string inject_dir;
    std::string dump_dir;

    static bool present(const char * name) { return std::getenv(name) != nullptr; }

    void load() {
        debug_shapes = present("V2_DEBUG_SHAPES");
        dump_pos = present("V2_DUMP_POS");
        dump_weight = present("V2_DUMP_WEIGHT");
        dump_nt4 = present("V2_DUMP_NT4");
        force_fp32 = present("V2_FORCE_GEMV_FP32");
        q8k_all = present("V2_Q8K_ALL");
        q8k_experts = present("V2_Q8K_EXPERTS");
        // デバイス MoE を既定にする。GPU のみの構成では router 後の host 読み戻しと
        // stream 同期が 40 層分なくなる。V2_HOST_MOE=1 のときだけ従来の
        // ホストループ（top id を CPU に読み戻す経路）へフォールバックする。
        device_moe = !present("V2_HOST_MOE");
        type_inventory = present("V2_TYPE_INVENTORY");
        cpu_timing = present("V2_CPU_TIMING");
        const char * dump = std::getenv("V2_DUMP_DIR");
        dump_dir = dump != nullptr ? dump : "";
        const char * layer = std::getenv("V2_INJECT_LAYER");
        const char * dir = std::getenv("V2_INJECT_DIR");
        if (layer != nullptr && dir != nullptr) {
            inject_enabled = true;
            inject_layer = std::atoi(layer);
            inject_dir = dir;
        }
    }
};

struct RankProfiler {
    std::vector<cudaEvent_t> events;
    std::vector<uint8_t> sections;
    size_t cursor = 0;
    bool overflow = false;
};

struct DecodeEngine::Impl {
    const GgufLoader * loader = nullptr;
    const ModelWeights * weights = nullptr;
    DecodeOptions options;
    RuntimeFlags flags;
    DeepSeek41Metadata metadata;
    Dsv4KvLayout kv_layout;
    std::array<RankData, 2> ranks;
    std::array<Dsv4KvCache, 2> kv_cache;
    // 層ごと・ランクごとの 384 エキスパート・デバイステーブル。
    // expert_tables[rank][layer] はその GPU 上の ExpertDeviceEntry 配列を指す。
    std::array<std::array<ExpertDeviceEntry *, kLayerCount>, 2> expert_tables{};
    std::array<ExpertDeviceEntry *, 2> expert_table_staging = {nullptr, nullptr};
    CpuMoePool cpu_pool;
    std::vector<float> cpu_input;
    std::vector<quant::block_q8_K> cpu_input_q8;
    std::vector<quant::block_q8_K> cpu_mid;
    std::vector<float> cpu_output;
    std::vector<float> cpu_expert_out;
    std::vector<CpuMoeRequest> cpu_requests;
    std::vector<uint32_t> cpu_slots;
    std::vector<float> cpu_activation;
    // rank 0 の並行投入（router 完了直後の GPU/CPU 並行実行）用。
    // copy stream は router_ready 待ち → IDs/weights/hidden の D2H を非同期に積む。
    // cpu_ready は host スレッドが pinned H2D を発行した直後に記録する。
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t router_ready_event = nullptr;
    cudaEvent_t copy_done_event = nullptr;
    cudaEvent_t cpu_ready_event = nullptr;
    float * pinned_cpu_output = nullptr;   // 8 * kEmbedding（実転送量は nt * kEmbedding * 4）
    std::thread cpu_host_thread;
    std::mutex cpu_host_mutex;
    std::condition_variable cpu_host_cv;
    bool cpu_host_go = false;
    bool cpu_host_shutdown = false;
    uint64_t cpu_host_generation = 0;
    uint64_t cpu_host_completed_generation = 0;
    uint32_t cpu_host_nt = 1;
    uint32_t cpu_host_layer = 0;
    int cpu_host_slots = 0;
    std::string cpu_host_error;
    std::vector<uint32_t> token_history;
    std::vector<int32_t> engram_ids;
    // 圧縮 IQ4_NL ブロック用 pinned ステージング（層ごとに 1 つ。8T x 24 rows x 8 blocks x 18B）
    static constexpr size_t kEngramMaxRows = 8 * 24;
    static constexpr size_t kEngramRowBytes = 8 * sizeof(quant::block_iq4_nl);
    static constexpr size_t kEngramLayerBytes = kEngramMaxRows * kEngramRowBytes;
    uint8_t * engram_host_blk[2] = {nullptr, nullptr};
    uint64_t * request_sequence = nullptr;
    uint64_t * done_sequence = nullptr;
    uint64_t mailbox_sequence = 0;
    uint32_t step_sequence = 0;
    // 40 層グラフで visible を丸める単位（= candidate_block_size、通常 8）。
    uint32_t visible_granularity = 8;
    uint32_t dump_position = 0;
    uint32_t dump_nt = 1;
    bool dump_all_tokens = false;
    std::string error;
    std::mutex error_mutex;
    bool initialized = false;
    bool profiling = false;
    std::array<RankProfiler, 2> profilers;
    ProfileData profile_data;

    // CPU MoE 計時（V2_CPU_TIMING=1 有効時のみ累積）。s4/s5/s6_down は
    // cpu_pool 側の累積（ns）を取得時に ms へ変換する。
    double cpu_timing_s1 = 0.0;      // ms: router_ready → D2H 完了（ホスト観測）
    double cpu_timing_s2 = 0.0;      // ms: D2H 完了 → submit 呼出開始
    double cpu_timing_s3 = 0.0;      // ms: 投入 → 最初のワーカー開始
    double cpu_timing_s6_host = 0.0; // ms: wait_idle 完了 → H2D 記録
    double cpu_timing_wall = 0.0;    // ms: submit → wait_idle 完了
    uint64_t cpu_timing_experts = 0;
    uint64_t cpu_timing_bytes = 0;
    uint64_t cpu_timing_batches = 0;
    uint64_t cpu_timing_tokens = 0;

    ~Impl() {
        // 並行投入のホストスレッドは CPU プールを参照するので、プール停止前に join する。
        if (cpu_host_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(cpu_host_mutex);
                cpu_host_shutdown = true;
                cpu_host_go = true;
            }
            cpu_host_cv.notify_all();
            cpu_host_thread.join();
        }
        cpu_pool.stop();
        for (auto & profiler : profilers) {
            for (cudaEvent_t event : profiler.events) cudaEventDestroy(event);
            profiler.events.clear();
        }
        if (request_sequence != nullptr) cudaFreeHost(request_sequence);
        if (done_sequence != nullptr) cudaFreeHost(done_sequence);
        for (auto & rank : ranks) {
            if (rank.output_exec != nullptr) cudaGraphExecDestroy(rank.output_exec);
            if (rank.output_graph != nullptr) cudaGraphDestroy(rank.output_graph);
            if (rank.layer_exec != nullptr) cudaGraphExecDestroy(rank.layer_exec);
            if (rank.layer_graph != nullptr) cudaGraphDestroy(rank.layer_graph);
            if (rank.allocator.base != nullptr) {
                cudaSetDevice(rank.rank);
                cudaFree(rank.allocator.base);
                rank.allocator.base = nullptr;
            }
            for (auto & table : expert_tables[rank.rank]) {
                if (table != nullptr) {
                    cudaSetDevice(rank.rank);
                    cudaFree(table);
                    table = nullptr;
                }
            }
            if (rank.pinned_top_ids != nullptr) cudaFreeHost(rank.pinned_top_ids);
            if (rank.pinned_top_weights != nullptr) cudaFreeHost(rank.pinned_top_weights);
            if (rank.pinned_cur != nullptr) cudaFreeHost(rank.pinned_cur);
            if (rank.pinned_expert_weights != nullptr) cudaFreeHost(rank.pinned_expert_weights);
            if (rank.pinned_ones != nullptr) cudaFreeHost(rank.pinned_ones);
            if (rank.graph_stream != nullptr) cudaStreamDestroy(rank.graph_stream);
            if (rank.stream != nullptr) cudaStreamDestroy(rank.stream);
        }
        for (auto * staging : expert_table_staging) {
            if (staging != nullptr) cudaFreeHost(staging);
        }
        expert_table_staging = {nullptr, nullptr};
        if (pinned_cpu_output != nullptr) cudaFreeHost(pinned_cpu_output);
        pinned_cpu_output = nullptr;
        if (copy_stream != nullptr) cudaStreamDestroy(copy_stream);
        copy_stream = nullptr;
        if (router_ready_event != nullptr) cudaEventDestroy(router_ready_event);
        if (copy_done_event != nullptr) cudaEventDestroy(copy_done_event);
        if (cpu_ready_event != nullptr) cudaEventDestroy(cpu_ready_event);
        router_ready_event = nullptr;
        copy_done_event = nullptr;
        cpu_ready_event = nullptr;
        for (auto & buffer : engram_host_blk) {
            if (buffer != nullptr) {
                cudaFreeHost(buffer);
                buffer = nullptr;
            }
        }
    }

    void set_error(const std::string & message) {
        std::lock_guard<std::mutex> lock(error_mutex);
        error = message;
    }

    static const char * type_name(uint32_t type) {
        switch (static_cast<quant::QuantType>(type)) {
            case quant::QuantType::F32: return "F32";
            case quant::QuantType::F16: return "F16";
            case quant::QuantType::BF16: return "BF16";
            case quant::QuantType::Q8_0: return "Q8_0";
            case quant::QuantType::Q6_K: return "Q6_K";
            case quant::QuantType::Q5_K: return "Q5_K";
            case quant::QuantType::IQ4_NL: return "IQ4_NL";
            case quant::QuantType::IQ1_S: return "IQ1_S";
            case quant::QuantType::IQ1_M: return "IQ1_M";
            case quant::QuantType::IQ2_XS: return "IQ2_XS";
            case quant::QuantType::IQ2_XXS: return "IQ2_XXS";
            case quant::QuantType::IQ2_S: return "IQ2_S";
            case quant::QuantType::Q8_K: return "Q8_K";
        }
        return "UNKNOWN";
    }

    void print_type_inventory() {
        std::array<std::array<uint32_t, 32>, 6> counts{};
        const char * groups[] = {"QKV", "COMP", "WO", "SHEXP", "OUT", "MOE"};
        static const char * fixed_groups[][2] = {
            {"QKV", "attn_q_a.weight"}, {"QKV", "attn_q_b.weight"},
            {"QKV", "attn_kv.weight"}, {"COMP", "attn_compressor_kv.weight"},
            {"COMP", "attn_compressor_gate.weight"}, {"COMP", "indexer.attn_k.weight"},
            {"COMP", "indexer.attn_q_b.weight"}, {"COMP", "indexer.proj.weight"},
            {"WO", "attn_output_a.weight"}, {"WO", "attn_output_b.weight"},
            {"SHEXP", "ffn_gate_shexp.weight"}, {"SHEXP", "ffn_up_shexp.weight"},
            {"SHEXP", "ffn_down_shexp.weight"},
        };
        const auto add = [&](const char * group, uint32_t type) {
            for (uint32_t g = 0; g < 6; ++g) {
                if (std::strcmp(groups[g], group) == 0 && type < 32) {
                    ++counts[g][type];
                    return;
                }
            }
        };
        for (uint32_t layer = 0; layer < 40; ++layer) {
            for (uint32_t rank = 0; rank < 2; ++rank) {
                for (const auto & entry : fixed_groups) {
                    const auto * tensor = weights->fixed_tensor(layer, rank, entry[1]);
                    if (tensor != nullptr && tensor->source != nullptr) add(entry[0], tensor->source->type);
                }
            }
            const std::string prefix = "blk." + std::to_string(layer) + ".";
            for (const char * suffix : {"ffn_gate_exps.weight", "ffn_up_exps.weight",
                                        "ffn_down_exps.weight"}) {
                const auto * info = loader->find_tensor(prefix + suffix);
                if (info != nullptr) add("MOE", info->type);
            }
        }
        for (uint32_t rank = 0; rank < 2; ++rank) {
            const auto * out = weights->global_tensor(rank, "output.weight");
            if (out != nullptr && out->source != nullptr) add("OUT", out->source->type);
        }
        std::fprintf(stderr, "[type-inventory] layer=40 group:type=count\n");
        for (uint32_t g = 0; g < 6; ++g) {
            for (uint32_t type = 0; type < 32; ++type) {
                if (counts[g][type] != 0) {
                    std::fprintf(stderr, "[type-inventory] %s:%s=%u\n",
                                 groups[g], type_name(type), counts[g][type]);
                }
            }
        }
    }

    void mark(RankData & data, ProfileSection section) {
        if (!profiling) return;
        auto & profiler = profilers[data.rank];
        if (profiler.cursor >= profiler.events.size()) {
            profiler.overflow = true;
            return;
        }
        if (cudaEventRecord(profiler.events[profiler.cursor], data.stream) != cudaSuccess) {
            profiler.overflow = true;
            return;
        }
        profiler.sections[profiler.cursor] = static_cast<uint8_t>(section);
        ++profiler.cursor;
    }

    void finalize_profile(uint32_t nt) {
        if (!profiling) return;
        profile_data.tokens += nt;
        for (uint32_t rank = 0; rank < 2; ++rank) {
            cudaSetDevice(static_cast<int>(rank));
            auto & profiler = profilers[rank];
            auto & totals = rank == 0 ? profile_data.gpu0 : profile_data.gpu1;
            for (size_t i = 0; i + 1 < profiler.cursor; ++i) {
                float milliseconds = 0.0f;
                if (cudaEventElapsedTime(&milliseconds, profiler.events[i],
                                         profiler.events[i + 1]) == cudaSuccess) {
                    totals[profiler.sections[i]] += static_cast<double>(milliseconds);
                }
            }
            if (profiler.overflow) ++profile_data.overflow;
            profiler.cursor = 0;
        }
    }

    bool initialize(const GgufLoader & loader_value, const ModelWeights & weights_value,
                    const DecodeOptions & options_value) {
        loader = &loader_value;
        weights = &weights_value;
        options = options_value;
        flags.load();
        error.clear();
        if (options.max_seq_len == 0 || options.max_seq_len > 204800 ||
            options.cpu_threads == 0 || options.cpu_threads > 64) {
            error = "invalid DecodeOptions";
            return false;
        }
        profiling = options.profile;
        if (profiling) {
            constexpr size_t kProfileEventCapacity = 2048;
            for (uint32_t rank = 0; rank < 2; ++rank) {
                auto & profiler = profilers[rank];
                profiler.events.resize(kProfileEventCapacity);
                profiler.sections.resize(kProfileEventCapacity);
                cudaSetDevice(static_cast<int>(rank));
                for (size_t i = 0; i < kProfileEventCapacity; ++i) {
                    if (cudaEventCreate(&profiler.events[i]) != cudaSuccess) {
                        error = "CUDA event creation failed for profiler";
                        return false;
                    }
                }
            }
        }
        try {
            metadata = read_metadata(loader_value);
        } catch (const std::exception & exception) {
            error = exception.what();
            return false;
        }
        kv_layout = ds41::kv_layout(Dsv4KvConfig{static_cast<uint32_t>(options.max_seq_len)});
        // 40 層グラフの visible 丸め単位。candidate_block_size と揃えることで、
        // 丸めた visible でも indexer の top-k 結果が通常経路と一致する。
        visible_granularity = metadata.candidate_block_size != 0
            ? metadata.candidate_block_size : 8;
        const size_t available = read_mem_available();
        if (available < 16ULL * 1024 * 1024 * 1024) {
            error = "MemAvailable is below 16 GiB";
            return false;
        }

        std::array<size_t, 2> workspace_bytes = {0, 0};
        std::array<size_t, 2> local_vocab = {0, 0};
        for (uint32_t rank = 0; rank < 2; ++rank) {
            const auto * output = weights_value.global_tensor(rank, "output.weight");
            const auto * query = weights_value.fixed_tensor(0, rank, "attn_q_b.weight");
            const auto * groups = weights_value.fixed_tensor(0, rank, "attn_output_a.weight");
            if (output == nullptr || query == nullptr || groups == nullptr) {
                error = "required fixed weight is missing";
                return false;
            }
            local_vocab[rank] = static_cast<size_t>(output->ne[1]);
            if (flags.debug_shapes && rank == 0) {
                const auto * out_b = weights_value.fixed_tensor(0, rank, "attn_output_b.weight");
                const auto print_ne = [](const char * tag, const DeviceTensor * t) {
                    if (t == nullptr) { std::fprintf(stderr, "[shape] %s null\n", tag); return; }
                    std::fprintf(stderr,
                                 "[shape] %s ne={%lld,%lld,%lld,%lld} rb=%zu nb=%zu src_ne={%lld,%lld,%lld,%lld} src_nb=%zu\n",
                                 tag, (long long)t->ne[0], (long long)t->ne[1],
                                 (long long)t->ne[2], (long long)t->ne[3], t->row_bytes, t->nbytes,
                                 (long long)t->source->ne[0], (long long)t->source->ne[1],
                                 (long long)t->source->ne[2], (long long)t->source->ne[3],
                                 t->source->nbytes);
                };
                print_ne("attn_q_b", query);
                print_ne("attn_output_a", groups);
                print_ne("attn_output_b", out_b);
            }
            BumpAllocator sizing;
            RankWorkspace layout;
            layout.layout(sizing, 8, static_cast<uint32_t>(query->ne[1] / kHeadDim),
                          static_cast<uint32_t>(groups->ne[2]), local_vocab[rank],
                          kv_layout.hca_cells, (kv_layout.hca_cells + 7) / 8);
            workspace_bytes[rank] = sizing.used;
            const size_t required = kv_layout.total_bytes + workspace_bytes[rank] +
                                     kExtraGpuReserve + 1536ULL * 1024 * 1024;
            if (weights_value.free_bytes()[rank] < required) {
                error = "Decode allocations exceed the V2-M1 GPU reserve";
                return false;
            }
        }

        for (uint32_t rank = 0; rank < 2; ++rank) {
            auto & data = ranks[rank];
            data.rank = static_cast<int>(rank);
            data.allreduce = std::make_unique<P2pAllReduceRing>(data.rank, 1 - data.rank,
                                                                8 * kEmbedding, 80);
            if (!data.allreduce->initialize()) {
                error = "P2P AllReduce init failed";
                return false;
            }
        }
        ranks[0].allreduce->connect(*ranks[1].allreduce);
        ranks[1].allreduce->connect(*ranks[0].allreduce);

        for (uint32_t rank = 0; rank < 2; ++rank) {
            auto & data = ranks[rank];
            if (!initialize_decode_kernels(static_cast<int>(rank))) {
                error = "quantization table init failed";
                return false;
            }
            if (cudaSetDevice(data.rank) != cudaSuccess || cudaStreamCreate(&data.stream) != cudaSuccess ||
                cudaStreamCreate(&data.graph_stream) != cudaSuccess) {
                error = "Decode stream init failed";
                return false;
            }
            data.active_stream = data.stream;
            data.allocator.capacity = kWorkspaceLimit;
            data.allocator.used = workspace_bytes[rank];
            if (cudaMalloc(&data.allocator.base, workspace_bytes[rank]) != cudaSuccess) {
                error = "Decode workspace allocation failed";
                return false;
            }
            // レイヤー内の小さな H2D/D2H を非同期化するための pinned ステージ。
            if (cudaHostAlloc(&data.pinned_top_ids, 8 * 6 * sizeof(int32_t),
                              cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&data.pinned_top_weights, 8 * 6 * sizeof(float),
                              cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&data.pinned_cur, 8 * kEmbedding * sizeof(float),
                              cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&data.pinned_expert_weights, 8 * 6 * 8 * sizeof(float),
                              cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&data.pinned_ones, 8 * sizeof(float),
                              cudaHostAllocDefault) != cudaSuccess) {
                error = "pinned staging allocation failed";
                return false;
            }
            // pinned_ones の内容は初期化後ずっと 1.0f なので、上書き競合は起きない。
            std::fill(data.pinned_ones, data.pinned_ones + 8, 1.0f);
            // engram 圧縮ブロック用 pinned ステージング（層ごとに 1 つ）。
            for (size_t e = 0; e < 2; ++e) {
                if (engram_host_blk[e] == nullptr &&
                    cudaHostAlloc(reinterpret_cast<void **>(&engram_host_blk[e]),
                                  kEngramMaxRows * kEngramRowBytes,
                                  cudaHostAllocDefault) != cudaSuccess) {
                    error = "engram staging allocation failed";
                    return false;
                }
            }
            BumpAllocator actual = data.allocator;
            actual.used = 0;
            const auto * query = weights_value.fixed_tensor(0, rank, "attn_q_b.weight");
            const auto * groups = weights_value.fixed_tensor(0, rank, "attn_output_a.weight");
            data.workspace.layout(actual, 8, static_cast<uint32_t>(query->ne[1] / kHeadDim),
                                  static_cast<uint32_t>(groups->ne[2]), local_vocab[rank],
                          kv_layout.hca_cells, (kv_layout.hca_cells + 7) / 8);
            if (cudaMemsetAsync(data.workspace.ones_hc, 0, 4 * kEmbedding * sizeof(float),
                                data.stream) != cudaSuccess) {
                error = "workspace init failed";
                return false;
            }
            std::vector<float> ones(4 * kEmbedding, 1.0f);
            if (cudaMemcpy(data.workspace.ones_hc, ones.data(), ones.size() * sizeof(float),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                error = "workspace ones copy failed";
                return false;
            }
        }
        for (uint32_t rank = 0; rank < 2; ++rank) {
            if (!ranks[rank].allreduce || !ranks[rank].allocator.base) {
                error = "rank workspace missing";
                return false;
            }
            if (!kv_cache[rank].initialize(static_cast<int>(rank),
                                           Dsv4KvConfig{static_cast<uint32_t>(options.max_seq_len)})) {
                error = "DSV4 KV allocation failed";
                return false;
            }
            cudaSetDevice(static_cast<int>(rank));
            if (cudaMemsetAsync(ranks[rank].workspace.zero_512, 0, 512 * sizeof(float),
                                ranks[rank].stream) != cudaSuccess) {
                error = "workspace zero init failed";
                return false;
            }
        }
        // 40 層 × 384 エキスパートのデバイステーブルを構築する。
        // owner_rank は ExpertLocation を 0=Gpu0 / 1=Gpu1 / 2=Cpu に対応させる。
        // 自ランクが所有しないエキスパートのデバイスポインタは nullptr にし、
        // 別 GPU のアドレスを誤って参照しないようにする。
        try {
            for (uint32_t rank = 0; rank < 2; ++rank) {
                auto & data = ranks[rank];
                cudaSetDevice(data.rank);
                if (cudaHostAlloc(&expert_table_staging[rank],
                                  kExpertCount * sizeof(ExpertDeviceEntry),
                                  cudaHostAllocDefault) != cudaSuccess) {
                    error = "expert table staging allocation failed";
                    return false;
                }
                for (uint32_t layer = 0; layer < kLayerCount; ++layer) {
                    const std::string layer_prefix = "blk." + std::to_string(layer) + ".";
                    const TensorInfo * gate_info =
                        loader->find_tensor(layer_prefix + "ffn_gate_exps.weight");
                    const TensorInfo * up_info =
                        loader->find_tensor(layer_prefix + "ffn_up_exps.weight");
                    const TensorInfo * down_info =
                        loader->find_tensor(layer_prefix + "ffn_down_exps.weight");
                    if (gate_info == nullptr || up_info == nullptr || down_info == nullptr) {
                        error = "expert tensor info missing for device table";
                        return false;
                    }
                    ExpertDeviceEntry * staging = expert_table_staging[rank];
                    for (uint32_t id = 0; id < kExpertCount; ++id) {
                        const auto & expert = weights->expert(layer, id);
                        ExpertDeviceEntry & entry = staging[id];
                        entry = ExpertDeviceEntry{};
                        entry.gate_row_bytes = quant::padded_row_bytes(
                            static_cast<quant::QuantType>(gate_info->type), gate_info->ne[0]);
                        entry.up_row_bytes = quant::padded_row_bytes(
                            static_cast<quant::QuantType>(up_info->type), up_info->ne[0]);
                        entry.down_row_bytes = quant::padded_row_bytes(
                            static_cast<quant::QuantType>(down_info->type), down_info->ne[0]);
                        entry.gate_type = static_cast<uint8_t>(gate_info->type);
                        entry.up_type = static_cast<uint8_t>(up_info->type);
                        entry.down_type = static_cast<uint8_t>(down_info->type);
                        uint8_t owner = 2;
                        if (expert.location == ExpertLocation::Gpu0) owner = 0;
                        else if (expert.location == ExpertLocation::Gpu1) owner = 1;
                        entry.owner_rank = owner;
                        if (owner == rank) {
                            entry.gate = expert.device_gate;
                            entry.up = expert.device_up;
                            entry.down = expert.device_down;
                        }
                    }
                    if (cudaMalloc(&expert_tables[rank][layer],
                                   kExpertCount * sizeof(ExpertDeviceEntry)) != cudaSuccess) {
                        error = "expert device table allocation failed";
                        return false;
                    }
                    if (cudaMemcpyAsync(expert_tables[rank][layer], staging,
                                        kExpertCount * sizeof(ExpertDeviceEntry),
                                        cudaMemcpyHostToDevice, data.stream) != cudaSuccess ||
                        cudaStreamSynchronize(data.stream) != cudaSuccess) {
                        error = "expert device table upload failed";
                        return false;
                    }
                }
            }
        } catch (const std::exception & exception) {
            error = exception.what();
            return false;
        }
        // CPU MoE の一時バッファは起動時に最大サイズで 1 回だけ確保し、
        // 以降の forward ではサイズ変更のみ（再確保なし）で再利用する。
        cpu_input_q8.resize(8 * 20);
        cpu_mid.resize(8 * 6 * 9);
        cpu_output.assign(8 * kEmbedding, 0.0f);
        cpu_expert_out.assign(8 * 6 * kEmbedding, 0.0f);
        cpu_requests.reserve(8 * 6);
        cpu_activation.resize(8 * 6 * kExpertFfn);
        if (flags.type_inventory) print_type_inventory();
        initialized = true;
        if (options.enable_cpu_moe && !cpu_pool.start(options.cpu_threads)) {
            error = "CPU MoE pool start failed";
            return false;
        }
        if (flags.cpu_timing) cpu_pool.set_timing_enabled(true);
        if (options.enable_cpu_moe) {
            // rank 0 専用の並行投入経路: copy stream / events / pinned バッファ / ホストスレッド。
            // 数値演算は従来経路と同一（同じ量子化・投入順序・固定順加算）。
            if (cudaSetDevice(0) != cudaSuccess ||
                cudaStreamCreate(&copy_stream) != cudaSuccess ||
                cudaEventCreateWithFlags(&router_ready_event, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&copy_done_event, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&cpu_ready_event, cudaEventDisableTiming) != cudaSuccess ||
                cudaHostAlloc(&pinned_cpu_output, 8 * kEmbedding * sizeof(float),
                              cudaHostAllocDefault) != cudaSuccess) {
                error = "CPU MoE parallel path init failed";
                return false;
            }
            cpu_host_thread = std::thread([this]() { cpu_host_loop(); });
        }
        if (cudaHostAlloc(&request_sequence, sizeof(uint64_t), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc(&done_sequence, sizeof(uint64_t), cudaHostAllocMapped) != cudaSuccess) {
            error = "CPU mailbox pinned allocation failed";
            return false;
        }
        *request_sequence = 0;
        *done_sequence = 0;
        return true;
    }

    void dump_host_debug(const std::string & name, const void * host, size_t bytes) {
        if (flags.dump_dir.empty()) return;
        std::filesystem::create_directories(flags.dump_dir);
        const std::string file =
            (flags.dump_pos ? "p" + std::to_string(dump_position) + "-" : "") + name + ".bin";
        std::ofstream stream(std::filesystem::path(flags.dump_dir) / file, std::ios::binary);
        stream.write(reinterpret_cast<const char *>(host), static_cast<std::streamsize>(bytes));
    }

    void dump_debug(const std::string & name, const float * device, size_t count) {
        if (flags.dump_dir.empty()) return;
        const size_t dump_count = dump_all_tokens ? dump_nt * count : count;
        cudaDeviceSynchronize();
        std::vector<float> values(dump_count);
        cudaMemcpy(values.data(), device, dump_count * sizeof(float), cudaMemcpyDeviceToHost);
        std::filesystem::create_directories(flags.dump_dir);
        std::ofstream stream(std::filesystem::path(flags.dump_dir) /
                             ((flags.dump_pos ? "p" + std::to_string(dump_position) + "-"
                                              : std::string()) + name + ".bin"),
                             std::ios::binary);
        stream.write(reinterpret_cast<const char *>(values.data()),
                     static_cast<std::streamsize>(values.size() * sizeof(float)));
    }

    bool prepare_engram(const std::vector<uint32_t> & tokens) {
        const size_t first = token_history.size();
        token_history.insert(token_history.end(), tokens.begin(), tokens.end());
        const size_t rows = tokens.size() * 24;
        engram_ids.resize(rows);
        const auto * table = weights->cpu_tensor("per_layer_token_embd.weight");
        if (table == nullptr) {
            error = "Engram table missing";
            return false;
        }
        if (metadata.engram_layers.size() > 2) {
            error = "Unsupported engram layer count";
            return false;
        }
        const auto map_token = [&](uint32_t token) -> uint32_t {
            return token < metadata.engram_token_map.size()
                ? static_cast<uint32_t>(metadata.engram_token_map[token]) : metadata.engram_pad;
        };
        for (size_t e = 0; e < metadata.engram_layers.size(); ++e) {
            for (size_t token = 0; token < tokens.size(); ++token) {
                const size_t history_index = first + token;
                uint32_t mapped[4];
                mapped[0] = map_token(tokens[token]);
                for (size_t order = 1; order < 4; ++order) {
                    if (mapped[order - 1] == metadata.engram_pad || history_index < order) {
                        mapped[order] = metadata.engram_pad;
                    } else {
                        mapped[order] = map_token(token_history[history_index - order]);
                    }
                }
                uint64_t rolling = static_cast<uint64_t>(mapped[0]) *
                                   metadata.engram_multipliers[e * 4];
                for (size_t order = 1; order < 4; ++order) {
                    rolling ^= static_cast<uint64_t>(mapped[order]) *
                               metadata.engram_multipliers[e * 4 + order];
                    for (size_t head = 0; head < 8; ++head) {
                        const size_t column = (order - 1) * 8 + head;
                        const size_t hash = e * 24 + column;
                        engram_ids[token * 24 + column] = static_cast<int32_t>(
                            rolling % metadata.engram_primes[hash] + metadata.engram_offsets[hash]);
                    }
                }
            }
            if (tokens.size() == 1) {
                dump_host_debug("engram_ids-" + std::to_string(metadata.engram_layers[e]),
                                engram_ids.data(), engram_ids.size() * sizeof(int32_t));
            }
            // 圧縮ブロック（24 rows x 8 blocks x 18B）を pinned stage へホスト転送し、
            // H2D は 1 回の非同期コピーにまとめて、GPU カーネルが直接デコードする。
            const uint8_t * table_data = table->data;
            uint8_t * staging = engram_host_blk[e];
            for (size_t row = 0; row < rows; ++row) {
                const int32_t id = engram_ids[row];
                if (id < 0) {
                    error = "Engram id out of range";
                    return false;
                }
                std::memcpy(staging + row * kEngramRowBytes,
                            table_data + static_cast<size_t>(id) * kEngramRowBytes,
                            kEngramRowBytes);
            }
            const size_t bytes = rows * kEngramRowBytes;
            for (auto & rank : ranks) {
                cudaSetDevice(rank.rank);
                if (cudaMemcpyAsync(rank.workspace.engram_dev_blk + e * kEngramLayerBytes,
                                    staging, bytes, cudaMemcpyHostToDevice, rank.stream) != cudaSuccess) {
                    error = "Engram gather failed";
                    return false;
                }
                if (!launch_engram_dequant(rank.workspace.engram_dev_blk + e * kEngramLayerBytes,
                                           rank.workspace.engram_rows + e * 8 * 6144,
                                           rows, 256, rank.stream)) {
                    error = "Engram dequant launch failed";
                    return false;
                }
            }
        }
        return true;
    }

    bool gemv(const DeviceTensor & weight, const float * input, float * output,
              uint32_t nt, RankData & data) {
        const auto type = static_cast<quant::QuantType>(weight.source->type);
        if (type == quant::QuantType::F32 || type == quant::QuantType::F16 ||
            type == quant::QuantType::BF16 || flags.force_fp32) {
            return launch_gemv(weight, input, output, nt, data.active_stream, true);
        }
        const size_t n = static_cast<size_t>(weight.ne[0]);
        const auto traits = quant::traits(type);
        const bool expert_type = type == quant::QuantType::IQ1_S ||
                                 type == quant::QuantType::IQ1_M ||
                                 type == quant::QuantType::IQ2_XXS ||
                                 type == quant::QuantType::IQ2_XS ||
                                 type == quant::QuantType::IQ2_S;
        const bool use_q8_k = traits.block_size == 256 &&
            (flags.q8k_all || (flags.q8k_experts && expert_type));
        const uint8_t kind = use_q8_k ? 1 : 2;
        // 起動前に必要ブロック数を計算し、作業領域容量と照合する。
        const size_t required_blocks = use_q8_k
            ? static_cast<size_t>(nt) * (n / 256)
            : static_cast<size_t>(nt) * (n / 32);
        const size_t capacity = use_q8_k
            ? data.workspace.q8_k_input_blocks
            : data.workspace.q8_input_blocks;
        if (required_blocks > capacity) {
            error = "q8 scratch capacity exceeded: " +
                    std::to_string(required_blocks) + " > " +
                    std::to_string(capacity) + " blocks (n=" + std::to_string(n) +
                    ", nt=" + std::to_string(nt) + ")";
            return false;
        }
        if (data.quantized_input_cache != input || data.quantized_n_cache != n ||
            data.quantized_nt_cache != nt || data.quantized_kind_cache != kind) {
            const bool ok = use_q8_k
                ? launch_quantize_q8_K(input, data.workspace.q8_k_input, n, nt, data.active_stream)
                : launch_quantize_q8_1(input, data.workspace.q8_input, n, nt, data.active_stream);
            if (!ok) return false;
            data.quantized_input_cache = input;
            data.quantized_n_cache = n;
            data.quantized_nt_cache = nt;
            data.quantized_kind_cache = kind;
        }
        return use_q8_k
            ? launch_gemv_q8_K(weight, input, data.workspace.q8_k_input, output, nt,
                               data.active_stream, true)
            : launch_gemv_q8_1(weight, input, data.workspace.q8_input, output, nt,
                               data.active_stream, true);
    }

    // indexer の参照先（topk_source / owner / compress ratio）を 1 か所で決める。
    // run_layer と 40 層グラフのキー計算で同じ値を使うための共有ヘルパー。
    struct IndexerOwner {
        uint32_t topk_source = 2;
        size_t topk_slot = 0;
        uint32_t owner = 2;
        uint32_t ratio = 0;
    };

    IndexerOwner indexer_owner(uint32_t layer) const {
        IndexerOwner result;
        for (size_t i = 0; i < metadata.indexer_sources.size(); ++i) {
            if (metadata.indexer_sources[i] <= layer) {
                result.topk_source = metadata.indexer_sources[i];
                result.topk_slot = i;
            }
        }
        for (uint32_t source : metadata.kv_sources) {
            if (source <= result.topk_source) result.owner = source;
        }
        result.ratio = metadata.compress_ratios[result.owner];
        return result;
    }

    // V1 と同じ可視セル数。ratio=2 は 2 トークンで 1 セル。
    uint32_t visible_for(uint32_t ratio, uint32_t position, uint32_t nt) const {
        const uint32_t last_position = position + nt - 1;
        return ratio == 2
            ? std::min<uint32_t>(kv_layout.csa_cells, (last_position + 1) / 2)
            : std::min<uint32_t>(kv_layout.hca_cells, last_position + 1);
    }

    // --- rank 0 並行投入: 専用ホストスレッド ---
    // main thread は router 完了直後に copy stream へ D2H を積み、ホストスレッドへ起動通知を出す。
    // ホストスレッドは copy_done 待ち → 量子化 → リクエスト構築 → submit → wait_idle →
    // 固定順合算 → pinned H2D → cpu_ready 記録 → 完了通知を行う。
    // 数値演算は従来経路と同一（quantize / submit / wait_idle / 固定順合算 / H2D）。
    void cpu_host_signal(uint32_t nt, uint32_t layer) {
        std::lock_guard<std::mutex> lock(cpu_host_mutex);
        cpu_host_nt = nt;
        cpu_host_layer = layer;
        ++cpu_host_generation;
        cpu_host_go = true;
        cpu_host_cv.notify_all();
    }

    // ホストスレッドの完了（cpu_ready 記録 / 0 スロット判定 / エラー）を待つ。
    // true は成功（cpu_host_slots にスロット数）。false はエラー（cpu_host_error）。
    bool cpu_host_wait_done() {
        uint64_t gen;
        {
            std::lock_guard<std::mutex> lock(cpu_host_mutex);
            gen = cpu_host_generation;
        }
        std::unique_lock<std::mutex> lock(cpu_host_mutex);
        cpu_host_cv.wait(lock, [this, gen] {
            return cpu_host_completed_generation >= gen;
        });
        return cpu_host_error.empty();
    }

    void finish_cpu_host_task(uint64_t generation, int slots, const std::string & error) {
        std::lock_guard<std::mutex> lock(cpu_host_mutex);
        cpu_host_slots = slots;
        cpu_host_error = error;
        cpu_host_completed_generation = generation;
        cpu_host_go = false;
        cpu_host_cv.notify_all();
    }

    void cpu_host_loop() {
        cudaSetDevice(0);
        // 計時のヘルパー: steady_clock の ms 差。計時無効時は絶対に呼ばない。
        auto ms_between = [](std::chrono::steady_clock::time_point a,
                             std::chrono::steady_clock::time_point b) {
            return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count())
                / 1e6;
        };
        for (;;) {
            uint64_t generation;
            uint32_t nt;
            uint32_t layer;
            {
                std::unique_lock<std::mutex> lock(cpu_host_mutex);
                cpu_host_cv.wait(lock, [this] { return cpu_host_go || cpu_host_shutdown; });
                if (cpu_host_shutdown) break;
                generation = cpu_host_generation;
                nt = cpu_host_nt;
                layer = cpu_host_layer;
                cpu_host_go = false;
            }
            const bool timing = flags.cpu_timing;
            const auto t_wake = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            auto & data = ranks[0];
            auto & ws = data.workspace;
            // D2H 完了待ち（IDs/weights/hidden が pinned バッファに書き込まれる）。
            if (cudaEventSynchronize(copy_done_event) != cudaSuccess) {
                if (timing) cpu_timing_s1 += ms_between(t_wake, std::chrono::steady_clock::now());
                finish_cpu_host_task(generation, 0, "CPU MoE D2H wait failed");
                continue;
            }
            const auto t_d2h_done = std::chrono::steady_clock::now();
            if (timing) cpu_timing_s1 += ms_between(t_wake, t_d2h_done);
            const auto * pinned_top_ids = data.pinned_top_ids;
            const auto * pinned_top_weights = data.pinned_top_weights;
            const auto * pinned_cur = data.pinned_cur;
            const std::string layer_prefix = "blk." + std::to_string(layer) + ".";
            const TensorInfo * gate_info = loader->find_tensor(layer_prefix + "ffn_gate_exps.weight");
            const TensorInfo * up_info = loader->find_tensor(layer_prefix + "ffn_up_exps.weight");
            const TensorInfo * down_info = loader->find_tensor(layer_prefix + "ffn_down_exps.weight");
            if (!gate_info || !up_info || !down_info) {
                finish_cpu_host_task(generation, 0, "CPU MoE expert tensor info missing");
                continue;
            }
            cpu_input_q8.resize(nt * 20);
            for (uint32_t token = 0; token < nt; ++token) {
                cpu::quantize_q8_k(pinned_cur + token * kEmbedding,
                                   cpu_input_q8.data() + token * 20, 20);
            }
            cpu_requests.clear();
            cpu_slots.clear();
            cpu_mid.resize(nt * 6 * 9);
            uint64_t batch_bytes = 0;
            uint64_t batch_experts = 0;
            for (uint32_t token = 0; token < nt; ++token) {
                std::fill(pinned_cpu_output + token * kEmbedding,
                          pinned_cpu_output + (token + 1) * kEmbedding, 0.0f);
            }
            for (uint32_t token = 0; token < nt; ++token) {
                for (uint32_t k = 0; k < 6; ++k) {
                    const uint32_t id = static_cast<uint32_t>(pinned_top_ids[token * 6 + k]);
                    const auto & expert = weights->expert(layer, id);
                    if (expert.location != ExpertLocation::Cpu) continue;
                    CpuMoeRequest request;
                    request.gate = expert.host_gate;
                    request.up = expert.host_up;
                    request.down = expert.host_down;
                    request.gate_type = static_cast<quant::QuantType>(gate_info->type);
                    request.up_type = static_cast<quant::QuantType>(up_info->type);
                    request.down_type = static_cast<quant::QuantType>(down_info->type);
                    request.input = cpu_input_q8.data() + token * 20;
                    request.input_blocks = 20;
                    request.activation = cpu_activation.data() + (token * 6 + k) * kExpertFfn;
                    request.mid_blocks = 9;
                    request.gate_rows = kExpertFfn;
                    request.down_rows = kEmbedding;
                    request.weight = pinned_top_weights[token * 6 + k];
                    request.timeout = nullptr;
                    const size_t slot = cpu_requests.size();
                    request.mid = cpu_mid.data() + slot * 9;
                    request.output = cpu_expert_out.data() + (token * 6 + k) * kEmbedding;
                    // row_begin/row_end は 0 のまま（チャンク分割なし）
                    cpu_requests.push_back(request);
                    cpu_slots.push_back(token * 6 + k);
                    ++batch_experts;
                    batch_bytes += static_cast<uint64_t>(request.gate_rows) * request.input_blocks *
                                   quant::block_bytes(request.gate_type) +
                                   static_cast<uint64_t>(request.gate_rows) * request.input_blocks *
                                   quant::block_bytes(request.up_type) +
                                   static_cast<uint64_t>(request.down_rows) * request.mid_blocks *
                                   quant::block_bytes(request.down_type);
                }
            }
            const int slots = static_cast<int>(cpu_slots.size());
            const auto t_prep_done = std::chrono::steady_clock::now();
            if (timing) cpu_timing_s2 += ms_between(t_d2h_done, t_prep_done);
            if (slots == 0) {
                if (timing) {
                    cpu_timing_bytes += batch_bytes;
                    cpu_timing_experts += batch_experts;
                }
                finish_cpu_host_task(generation, 0, "");
                continue;
            }
            const auto t_submit = std::chrono::steady_clock::now();
            cpu_pool.submit_full_experts(cpu_requests);
            if (!cpu_pool.wait_idle()) {
                if (timing) cpu_timing_wall += ms_between(t_submit, std::chrono::steady_clock::now());
                finish_cpu_host_task(generation, 0, "CPU MoE timeout");
                continue;
            }
            const auto t_wait_done = std::chrono::steady_clock::now();
            const auto pool_timing = cpu_pool.timing();
            if (timing) {
                cpu_timing_s3 += static_cast<double>(pool_timing.first_claim_ns) / 1e6;
                cpu_timing_wall += ms_between(t_submit, t_wait_done);
                cpu_timing_experts += batch_experts;
                cpu_timing_bytes += batch_bytes;
                cpu_timing_batches += 1;
            }
            // 固定順加算（k=0..5）。決定性維持のため順序を変えない。
            for (const uint32_t slot : cpu_slots) {
                const uint32_t token = slot / 6;
                const float * source = cpu_expert_out.data() + static_cast<size_t>(slot) * kEmbedding;
                float * destination = pinned_cpu_output + static_cast<size_t>(token) * kEmbedding;
                for (size_t i = 0; i < kEmbedding; ++i) destination[i] += source[i];
            }
            // pinned H2D を copy stream に積み、完了イベントを記録する。
            if (cudaMemcpyAsync(ws.cpu_partial, pinned_cpu_output,
                                static_cast<size_t>(nt) * kEmbedding * sizeof(float),
                                cudaMemcpyHostToDevice, copy_stream) != cudaSuccess ||
                cudaEventRecord(cpu_ready_event, copy_stream) != cudaSuccess) {
                if (timing) cpu_timing_s6_host += ms_between(t_wait_done, std::chrono::steady_clock::now());
                finish_cpu_host_task(generation, slots, "CPU MoE H2D failed");
                continue;
            }
            if (timing) cpu_timing_s6_host += ms_between(t_wait_done, std::chrono::steady_clock::now());
            finish_cpu_host_task(generation, slots, "");
        }
    }

    // グラフのキーに使う visible の切り上げ。candidate_block_size（通常 8）単位に
    // すると (bucket - 1) / block_size == (visible - 1) / block_size が常に成り立ち、
    // candidate_blocks の newest ブロックへのブーストと block_count が通常経路と一致する。
    uint32_t align_visible(uint32_t visible) const {
        const uint32_t granularity = visible_granularity;
        return (visible + granularity - 1) / granularity * granularity;
    }

    bool run_layer(uint32_t layer, uint32_t rank, uint32_t nt, uint32_t position,
                   bool bucketed) {
        auto & data = ranks[rank];
        auto & ws = data.workspace;
        data.layer = layer;
        data.quantized_input_cache = nullptr;
        cudaSetDevice(data.rank);
        const auto layer_prefix = "blk." + std::to_string(layer) + ".";
        const bool compressed_rope = metadata.compress_ratios[layer] != 0;
        const RopeParams & attn_rope = compressed_rope ? metadata.compressed_rope
                                                       : metadata.raw_rope;
        const auto get = [&](const std::string & name) -> const DeviceTensor * {
            return fixed(*weights, layer, rank, name);
        };
        const uint32_t input_buffer = layer & 1u;
        const uint32_t output_buffer = 1u - input_buffer;
        if (nt == 1) {
            if (flags.inject_enabled && flags.inject_layer >= 0 &&
                static_cast<uint32_t>(flags.inject_layer) == layer) {
                const auto read_dump = [&](const std::string & name, float * destination,
                                           size_t count) -> bool {
                    std::ifstream input(std::filesystem::path(flags.inject_dir) / (name + ".bin"),
                                        std::ios::binary);
                    if (!input) return false;
                    input.seekg(20);
                    std::vector<float> values(count);
                    input.read(reinterpret_cast<char *>(values.data()),
                               static_cast<std::streamsize>(count * sizeof(float)));
                    if (!input) return false;
                    // デバッグ注入のみ。pageable メモリなので呼び出し中に
                    // ドライバのステージングへコピーされ、後続カーネルとは
                    // data.stream の順序で同期する。
                    return cudaMemcpyAsync(destination, values.data(), count * sizeof(float),
                                           cudaMemcpyHostToDevice, data.stream) == cudaSuccess;
                };
                const std::string previous = std::to_string(layer - 1);
                if (layer > 0 &&
                    (!read_dump("l_out-" + previous, ws.inp_l[input_buffer],
                                4 * kEmbedding) ||
                     !read_dump("hc_pre-" + previous + "#1", ws.pre_prev[0], 4))) {
                    set_error("layer input injection failed");
                    return false;
                }
            }
        }
        if (layer == 1 || layer == 14) {
            mark(data, ProfileSection::ENG);
            data.stage = "Engram";
            size_t engram_index = 0;
            for (size_t i = 0; i < metadata.engram_layers.size(); ++i) {
                if (metadata.engram_layers[i] == layer) engram_index = i;
            }
            const float * engram_rows = ws.engram_rows + engram_index * 8 * 6144;
            if (rank == 0 && nt == 1) {
                dump_debug("engram_rows-" + std::to_string(layer), engram_rows, 6144);
            }
            const auto * engram_kv = get("engram_kv.weight");
            const auto * engram_gate = get("engram_gate.weight");
            if (!engram_kv || !engram_gate ||
                !gemv(*engram_kv, engram_rows, ws.engram_output, nt, data) ||
                !launch_engram_apply(ws.inp_l[input_buffer], ws.engram_output,
                                     reinterpret_cast<const float *>(engram_gate->data),
                                     kEmbedding, nt, data.stream)) return false;
            if (rank == 0 && nt == 1) {
                dump_debug("engram_apply-" + std::to_string(layer),
                           ws.inp_l[input_buffer], 4 * kEmbedding);
            }
        }

        mark(data, ProfileSection::HC);
        data.stage = "attention HC";
        // 残差バッファは指し先だけ差し替えて D2D コピーを避ける（rc: residual は
        // hc_post でのみ読むため、コピー自体は不要）。
        ws.residual = ws.inp_l[input_buffer];
        if (!launch_rms_norm(ws.inp_l[input_buffer], ws.ones_hc, ws.flat, 4 * kEmbedding, nt,
                             metadata.norm_eps, data.stream)) return false;
        const auto * hc_attn = get("hc_attn_fn.weight");
        const auto * hc_attn_scale = get("hc_attn_scale.weight");
        const auto * hc_attn_base = get("hc_attn_base.weight");
        if (!hc_attn || !hc_attn_scale || !hc_attn_base ||
            !launch_hc_mixes(ws.flat, *hc_attn, reinterpret_cast<const float *>(hc_attn_scale->data),
                             reinterpret_cast<const float *>(hc_attn_base->data), ws.mixes[0], nt,
                             data.stream) ||
            !launch_hc_activation_sinkhorn(ws.mixes[0],
                                           reinterpret_cast<const float *>(hc_attn_scale->data),
                                           reinterpret_cast<const float *>(hc_attn_base->data),
                                           ws.pre[0], ws.post[0], ws.comb[0], nt,
                                           metadata.sinkhorn_eps, data.stream)) return false;
        if (layer == 0) {
            // 各 token の先頭ストリームのみ抽出する（[token][4 ストリーム][5120] の stride 考慮）。
            const size_t extract_total = static_cast<size_t>(nt) * kEmbedding;
            const unsigned int extract_blocks = static_cast<unsigned int>(
                (extract_total + 255) / 256);
            extract_first_stream_kernel<<<extract_blocks, 256, 0, data.stream>>>(
                ws.inp_l[input_buffer], ws.cur, kEmbedding, nt);
            if (cudaGetLastError() != cudaSuccess) return false;
        } else if (!launch_hc_pre(ws.inp_l[input_buffer], ws.pre_prev[0], ws.cur,
                                  kEmbedding, nt, data.stream)) {
            return false;
        }
        if (rank == 0 && nt == 1) {
            dump_debug("hc_attn_pre-" + std::to_string(layer), ws.cur, kEmbedding);
        }
        mark(data, ProfileSection::QKV);
        data.stage = "Q/KV projection";
        const auto * attn_norm = get("attn_norm.weight");
        if (!attn_norm || !launch_rms_norm(ws.cur, reinterpret_cast<const float *>(attn_norm->data),
                                           ws.cur, kEmbedding, nt, metadata.norm_eps, data.stream)) return false;
        if (rank == 0 && nt == 1) {
            dump_debug("attn_norm-" + std::to_string(layer), ws.cur, kEmbedding);
        }
        const auto * q_a = get("attn_q_a.weight");
        const auto * q_a_norm = get("attn_q_a_norm.weight");
        const auto * q_b = get("attn_q_b.weight");
        if (!q_a || !q_a_norm || !q_b || !gemv(*q_a, ws.cur, ws.qr, nt, data) ||
            !launch_rms_norm(ws.qr, reinterpret_cast<const float *>(q_a_norm->data), ws.qr,
                             1280, nt, metadata.norm_eps, data.stream) ||
            !gemv(*q_b, ws.qr, ws.q, nt, data)) return false;
        if (rank == 0 && nt == 1) {
            dump_debug("qr_norm-" + std::to_string(layer), ws.qr, 1280);
            dump_debug("q_prerope-" + std::to_string(layer), ws.q,
                       static_cast<size_t>(q_b->ne[1]));
        }
        if (!launch_rope_heads(ws.q, ws.q,
                               static_cast<uint32_t>(q_b->ne[1] / kHeadDim), kHeadDim,
                               nt, ws.positions, attn_rope, data.stream)) return false;
        if (rank == 0 && nt == 1) {
            dump_debug("q-" + std::to_string(layer), ws.q,
                       static_cast<size_t>(q_b->ne[1]));
        }
        const auto * kv_weight = get("attn_kv.weight");
        const auto * kv_norm = get("attn_kv_a_norm.weight");
        if (!kv_weight || !kv_norm || !gemv(*kv_weight, ws.cur, ws.kv, nt, data) ||
            !launch_rms_norm(ws.kv, reinterpret_cast<const float *>(kv_norm->data), ws.kv,
                             kHeadDim, nt, metadata.norm_eps, data.stream)) return false;
        if (rank == 0 && nt == 1) {
            dump_debug("kv_prerope-" + std::to_string(layer), ws.kv, kHeadDim);
        }
        if (!launch_rope(ws.kv, ws.kv, kHeadDim, nt, ws.positions, attn_rope, data.stream)) return false;
        if (rank == 0 && nt == 1) {
            dump_debug("kv-" + std::to_string(layer), ws.kv, kHeadDim);
        }
        mark(data, ProfileSection::COMP);
        data.stage = "raw attention";
        __half * raw_cache = kv_cache[rank].raw_k(layer);
        if (raw_cache == nullptr ||
            !launch_write_raw_k(ws.kv, raw_cache, ws.positions, nt, data.stream) ||
            !launch_gather_raw_k(raw_cache, ws.positions, ws.raw_gather, ws.raw_mask, nt,
                                 kRawCells, data.stream)) return false;

        const bool kv_source = std::find(metadata.kv_sources.begin(), metadata.kv_sources.end(),
                                         layer) != metadata.kv_sources.end();
        if (kv_source) {
            data.stage = "compressor";
            const uint32_t ratio = metadata.compress_ratios[layer];
            const auto * compressor_kv = get("attn_compressor_kv.weight");
            const auto * compressor_norm = get("attn_compressor_norm.weight");
            const auto * indexer_k = get("indexer.attn_k.weight");
            const auto * indexer_k_norm = get("indexer.k_norm.weight");
            if (!compressor_kv || !compressor_norm || !indexer_k || !indexer_k_norm ||
                !gemv(*compressor_kv, ws.cur, ws.compressor_u, nt, data)) return false;
            if (ratio == 2) {
                const auto * compressor_gate = get("attn_compressor_gate.weight");
                if (!compressor_gate ||
                    !gemv(*compressor_gate, ws.cur, ws.compressor_score, nt, data)) return false;
            } else {
                cudaMemcpyAsync(ws.compressor_score, ws.zero_512, nt * 512 * sizeof(float),
                                cudaMemcpyDeviceToDevice, data.stream);
            }
            __half * compressed_cache = ratio == 2 ? kv_cache[rank].csa_k(layer)
                                                    : kv_cache[rank].hca_k();
            if (compressed_cache == nullptr ||
                !launch_compressor_state(ws.compressor_u, ws.compressor_score, ws.positions,
                                         ratio == 2 ? kv_cache[rank].csa_state_kv(layer)
                                                    : kv_cache[rank].hca_state_kv(),
                                         ratio == 2 ? kv_cache[rank].csa_state_score(layer)
                                                    : kv_cache[rank].hca_state_score(),
                                         ratio, ratio, ws.compressor_raw, ws.compressor_valid,
                                         nt, data.stream) ||
                !launch_rms_norm(ws.compressor_raw,
                                 reinterpret_cast<const float *>(compressor_norm->data),
                                 ws.compressor_normed, 512, nt, metadata.norm_eps, data.stream) ||
                !gemv(*indexer_k, ws.compressor_normed, ws.index_key, nt, data) ||
                !launch_rms_norm(ws.index_key,
                                 reinterpret_cast<const float *>(indexer_k_norm->data),
                                 ws.index_key, 128, nt, metadata.norm_eps, data.stream)) return false;
            // ホストからの同期コピーをやめ、ws.positions からデバイス上で作る。
            compute_block_positions_kernel<<<(nt + 31) / 32, 32, 0, data.stream>>>(
                ws.positions, ws.block_positions, nt, ratio == 2 ? 1 : 0);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (!launch_rope(ws.compressor_normed, ws.compressor_normed, 512, nt,
                             ws.block_positions, metadata.compressed_rope, data.stream) ||
                !launch_indexer_rope(ws.index_key, ws.index_key, ws.block_positions,
                                     metadata.indexer_rope, 1, nt, data.stream) ||
                !launch_write_compressed_k(ws.compressor_normed, ws.index_key, ws.positions,
                                           ws.compressor_valid, ratio, compressed_cache, nt,
                                           data.stream)) return false;
        }

        const __half * attention_k = ws.raw_gather;
        const float * attention_mask = ws.raw_mask;
        uint32_t n_kv = kRawCells;
        const IndexerOwner indexer = indexer_owner(layer);
        const uint32_t topk_source = indexer.topk_source;
        const size_t topk_slot = indexer.topk_slot;
        const uint32_t owner = indexer.owner;
        const uint32_t owner_ratio = indexer.ratio;
        const uint32_t visible = visible_for(owner_ratio, position, nt);
        // 40 層グラフでは indexer のグリッドと top-k の走査範囲を
        // candidate_block_size 単位の上限に固定する（再キャプチャ頻度を下げるため）。
        // 余った行は fill_indexer_mask_kernel が -inf で埋めるので結果は通常経路と一致する。
        const uint32_t visible_arg = bucketed ? align_visible(visible) : visible;
        if (layer >= 2 && visible > 0) {
            data.stage = "Lightning Indexer";
            if (layer == topk_source) {
                data.stage = "Lightning Indexer projection";
                const auto * indexer_q = get("indexer.attn_q_b.weight");
                const auto * indexer_proj = get("indexer.proj.weight");
                if (!indexer_q || !indexer_proj ||
                    !gemv(*indexer_q, ws.qr, ws.indexer_q, nt, data) ||
                    !launch_indexer_rope(ws.indexer_q, ws.indexer_q, ws.positions,
                                         metadata.indexer_rope, metadata.indexer_heads, nt,
                                         data.stream) ||
                    !gemv(*indexer_proj, ws.cur, ws.indexer_w, nt, data) ||
                    !launch_scale(ws.indexer_w, 1.0f / 64.0f, nt * 32, data.stream)) return false;
                // 可視範囲はデバイス上の positions から token ごとに求めて
                // mask を埋める。先行 token の可視範囲は狭いため、token ごとに
                // 0.0f / -INFINITY を区別する（nt>1 の漏れ防止）。rows は
                // キャプチャ時に丸めた上限（= グラフのキー）で固定する。
                const uint32_t cells = owner_ratio == 2 ? kv_layout.csa_cells
                                                        : kv_layout.hca_cells;
                const uint32_t rows = visible_arg;
                const uint32_t total = rows * nt;
                const uint32_t threads = 256;
                const uint32_t blocks = (total + threads - 1) / threads;
                if (total != 0) {
                    fill_indexer_mask_kernel<<<blocks, threads, 0, data.stream>>>(
                        ws.indexer_mask, ws.positions, nt, owner_ratio, cells, rows);
                    if (cudaGetLastError() != cudaSuccess) return false;
                }
                data.stage = "Lightning Indexer score";
                const __half * compressed_cache = owner_ratio == 2
                    ? kv_cache[rank].csa_k(owner) : kv_cache[rank].hca_k();
                if (compressed_cache == nullptr ||
                    !launch_indexer_score(ws.indexer_q, compressed_cache, ws.indexer_w,
                                          ws.indexer_mask, ws.indexer_score, visible_arg, nt,
                                          data.stream)) return false;
                data.stage = "Lightning Indexer top-k";
                const uint8_t * candidate = nullptr;
                if (topk_source == 20) {
                    data.stage = "Lightning Indexer candidate";
                    cudaMemsetAsync(ws.candidate_mask, 0,
                                    ((kv_layout.hca_cells + 7) / 8) * 8, data.stream);
                    const uint32_t block_count =
                        (visible_arg + metadata.candidate_block_size - 1) / metadata.candidate_block_size;
                    if (block_count <= metadata.candidate_blocks) {
                        cudaMemsetAsync(ws.candidate_mask, 1,
                                        static_cast<size_t>(block_count) * nt, data.stream);
                    } else if (!launch_candidate_blocks(ws.indexer_score, ws.positions,
                                                        owner_ratio, cells,
                                                        metadata.candidate_block_size,
                                                        metadata.candidate_blocks, ws.candidate_ids,
                                                        ws.candidate_mask, nt, data.stream)) {
                        return false;
                    }
                    candidate = ws.candidate_mask;
                }
                data.stage = "Lightning Indexer top-k rows";
                // Always clear the full slot: gather/combine consume k = indexer_topk
                // entries and unselected rows must stay masked as -1.
                if (!launch_topk_rows(ws.indexer_score, candidate, visible_arg,
                                      std::min(metadata.indexer_topk, 512u),
                                      metadata.candidate_block_size,
                                      ws.topk_cache[topk_slot], nt, data.stream)) return false;
            }
            data.stage = "Lightning Indexer gather";
            const __half * compressed_cache = owner_ratio == 2
                ? kv_cache[rank].csa_k(owner) : kv_cache[rank].hca_k();
            const size_t compressed_capacity = owner_ratio == 2 ? kv_layout.csa_cells
                                                                 : kv_layout.hca_cells;
            if (compressed_cache == nullptr ||
                !launch_gather_compressed_k(compressed_cache, ws.topk_cache[topk_slot],
                                            ws.selected_k, compressed_capacity, nt,
                                            std::min(metadata.indexer_topk, 512u), data.stream) ||
                !launch_combine_attention_k(ws.raw_gather, ws.selected_k,
                                            ws.topk_cache[topk_slot], ws.combined_k,
                                            ws.raw_mask, ws.combined_mask, nt,
                                            std::min(metadata.indexer_topk, 512u), data.stream)) return false;
            attention_k = ws.combined_k;
            attention_mask = ws.combined_mask;
            n_kv = 768;
        }
        mark(data, ProfileSection::FA);
        const auto * sinks = get("attn_sinks.weight");
        if (!sinks || !launch_flash_attention(ws.q, attention_k, attention_mask,
                                              reinterpret_cast<const float *>(sinks->data), ws.attention,
                                              static_cast<uint32_t>(q_b->ne[1] / kHeadDim), n_kv,
                                              nt, data.stream) ||
            !launch_derope_heads(ws.attention, ws.attention,
                                 static_cast<uint32_t>(q_b->ne[1] / kHeadDim), kHeadDim,
                                 nt, ws.positions, attn_rope, data.stream)) return false;
        mark(data, ProfileSection::WO);
        data.stage = "attention output projections";
        if (rank == 0 && nt == 1) {
            dump_debug("attn_heads-" + std::to_string(layer),
                       ws.attention, static_cast<size_t>(q_b->ne[1]));
            dump_debug("attn_sinks-" + std::to_string(layer),
                       reinterpret_cast<const float *>(sinks->data),
                       static_cast<size_t>(q_b->ne[1] / kHeadDim));
        }
        const auto * output_a = get("attn_output_a.weight");
        const auto * output_b = get("attn_output_b.weight");
        if (!output_a || !output_b) return false;
        for (uint32_t group = 0; group < static_cast<uint32_t>(output_a->ne[2]); ++group) {
            DeviceTensor view = *output_a;
            view.data += static_cast<size_t>(group) * output_a->ne[1] * output_a->row_bytes;
            view.ne[2] = 1;
            for (uint32_t token = 0; token < nt; ++token) {
                if (!gemv(view, ws.attention + token * q_b->ne[1] +
                                         group * static_cast<size_t>(output_a->ne[0]),
                                 ws.output_a + token * output_a->ne[1] * output_a->ne[2] +
                                 group * output_a->ne[1], 1, data)) return false;
            }
        }
        if (!gemv(*output_b, ws.output_a, ws.attention_partial, nt, data)) return false;
        mark(data, ProfileSection::AR1);
        if (!data.allreduce->launch(ws.attention_partial, ws.attention_reduced, nt * kEmbedding,
                                    layer * 2, data.stream)) return false;
        mark(data, ProfileSection::WO);
        if (nt == 1) {
            const std::string tag = std::to_string(layer) + (rank == 0 ? "" : "-gpu1");
            dump_debug("o_lora-" + tag, ws.output_a,
                       static_cast<size_t>(output_a->ne[1]) * output_a->ne[2]);
            dump_debug("attn_partial-" + tag, ws.attention_partial, kEmbedding);
        }
        if (!launch_hc_post(ws.attention_reduced, ws.residual, ws.post[0], ws.comb[0],
                            ws.inp_l[output_buffer], kEmbedding, nt, data.stream)) return false;
        if (nt == 1) {
            dump_debug("attn_out-" + std::to_string(layer) + "-gpu" + std::to_string(rank),
                       ws.attention_reduced, kEmbedding);
            dump_debug("hc_attn_post-" + std::to_string(layer) + "-gpu" + std::to_string(rank),
                       ws.inp_l[output_buffer], 4 * kEmbedding);
        }

        mark(data, ProfileSection::HC);
        data.stage = "FFN HC";
        ws.residual = ws.inp_l[output_buffer];
        if (!launch_rms_norm(ws.inp_l[output_buffer], ws.ones_hc, ws.flat, 4 * kEmbedding, nt,
                             metadata.norm_eps, data.stream)) return false;
        const auto * hc_ffn = get("hc_ffn_fn.weight");
        const auto * hc_ffn_scale = get("hc_ffn_scale.weight");
        const auto * hc_ffn_base = get("hc_ffn_base.weight");
        if (!hc_ffn || !hc_ffn_scale || !hc_ffn_base ||
            !launch_hc_mixes(ws.flat, *hc_ffn, reinterpret_cast<const float *>(hc_ffn_scale->data),
                             reinterpret_cast<const float *>(hc_ffn_base->data), ws.mixes[1], nt,
                             data.stream) ||
            !launch_hc_activation_sinkhorn(ws.mixes[1],
                                           reinterpret_cast<const float *>(hc_ffn_scale->data),
                                           reinterpret_cast<const float *>(hc_ffn_base->data),
                                           ws.pre[1], ws.post[1], ws.comb[1], nt,
                                           metadata.sinkhorn_eps, data.stream) ||
            !launch_hc_pre(ws.inp_l[output_buffer], ws.pre[0], ws.cur,
                           kEmbedding, nt, data.stream)) return false;
        if (rank == 0 && nt == 1) {
            dump_debug("hc_ffn_pre-" + std::to_string(layer), ws.cur, kEmbedding);
            dump_debug("hc_pre_attn-" + std::to_string(layer), ws.pre[0], 4);
            dump_debug("hc_pre_ffn-" + std::to_string(layer), ws.pre[1], 4);
            dump_debug("post_attn-" + std::to_string(layer), ws.post[0], 4);
            dump_debug("comb_attn-" + std::to_string(layer), ws.comb[0], 16);
            dump_debug("post_ffn-" + std::to_string(layer), ws.post[1], 4);
            dump_debug("comb_ffn-" + std::to_string(layer), ws.comb[1], 16);
        }
        const auto * ffn_norm = get("ffn_norm.weight");
        if (!ffn_norm || !launch_rms_norm(ws.cur, reinterpret_cast<const float *>(ffn_norm->data),
                                          ws.cur, kEmbedding, nt, metadata.norm_eps, data.stream)) return false;
        if (nt == 1) {
            dump_debug("ffn_norm-" + std::to_string(layer) + "-gpu" + std::to_string(rank),
                       ws.cur, kEmbedding);
        }
        // MOE_GPU を 6 区間に分離計時する（router GEMV / router_top6 / hidden 量子化 /
        // gate-up / 中間量子化 / down）。区間はイベントの区切りに対応する。
        // 区間の区切り位置はカーネル呼び出しの直後に置く。
        mark(data, ProfileSection::MOE_GPU_GEMV);
        data.stage = "router";
        const auto * router = get("ffn_gate_inp.weight");
        const auto * bias = get("exp_probs_b.bias");
        if (!router || !bias || !gemv(*router, ws.cur, ws.router_logits, nt, data)) return false;
        mark(data, ProfileSection::MOE_GPU_TOP6);
        if (!launch_router_top6(ws.router_logits, reinterpret_cast<const float *>(bias->data),
                                ws.router_probs, ws.top_ids, ws.top_weights, nt, data.stream)) return false;
        if (rank == 0 && nt == 1) {
            dump_debug("ffn_moe_logits-" + std::to_string(layer), ws.router_logits, 384);
            dump_debug("ffn_moe_topk-" + std::to_string(layer),
                       reinterpret_cast<const float *>(ws.top_ids), 6);
            dump_debug("ffn_moe_weights_scaled-" + std::to_string(layer), ws.top_weights, 6);
        }
        cudaMemsetAsync(ws.moe_partial, 0, nt * kEmbedding * sizeof(float), data.stream);
        mark(data, ProfileSection::MOE_GPU_HIDEQ);

        const TensorInfo * gate_info = loader->find_tensor(layer_prefix + "ffn_gate_exps.weight");
        const TensorInfo * up_info = loader->find_tensor(layer_prefix + "ffn_up_exps.weight");
        const TensorInfo * down_info = loader->find_tensor(layer_prefix + "ffn_down_exps.weight");
        if (!gate_info || !up_info || !down_info) return false;

        const bool cpu_moe_active = (rank == 0 && options.enable_cpu_moe);
        // デバイス MoE + CPU MoE 併用時は router 完了直後に copy stream へ D2H を積み、
        // 専用ホストスレッドに CPU MoE 経路を任せる。compute stream は即座に GPU experts へ
        // 投入し、CPU 経路と GPU ワークが並行して進む（露出 CPU 遅延の短縮）。
        // ホスト側 GPU ループや非デバイス MoE は従来経路（ホスト同期 + main thread で投入）を維持する。
        const bool parallel_cpu = cpu_moe_active && flags.device_moe;
        const size_t top_count = static_cast<size_t>(nt) * 6;

        if (parallel_cpu) {
            // router_ready を記録し、copy stream はそれを待って IDs/weights/hidden の
            // D2H を非同期に積む。compute stream はこのまま GPU experts へ進む（ホスト同期なし）。
            cudaEventRecord(router_ready_event, data.stream);
            cudaStreamWaitEvent(copy_stream, router_ready_event, 0);
            cudaMemcpyAsync(data.pinned_top_ids, ws.top_ids, top_count * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, copy_stream);
            cudaMemcpyAsync(data.pinned_top_weights, ws.top_weights, top_count * sizeof(float),
                            cudaMemcpyDeviceToHost, copy_stream);
            cudaMemcpyAsync(data.pinned_cur, ws.cur,
                            static_cast<size_t>(nt) * kEmbedding * sizeof(float),
                            cudaMemcpyDeviceToHost, copy_stream);
            cudaEventRecord(copy_done_event, copy_stream);
            // ホストスレッドへ起動通知（D2H 完了後に pinned バッファを読む）。
            cpu_host_signal(nt, layer);
        } else {
            // CPU エキスパート選択とホスト側 GPU ループだけが host の top id を必要とする。
            // デバイス MoE かつ CPU MoE 無効なら、router 後の同期・読み戻しを完全に省く。
            const bool need_host_ids = cpu_moe_active || !flags.device_moe;
            if (need_host_ids) {
                cudaMemcpyAsync(data.pinned_top_ids, ws.top_ids, top_count * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, data.stream);
                cudaMemcpyAsync(data.pinned_top_weights, ws.top_weights, top_count * sizeof(float),
                                cudaMemcpyDeviceToHost, data.stream);
                if (cpu_moe_active) {
                    cudaMemcpyAsync(data.pinned_cur, ws.cur,
                                    static_cast<size_t>(nt) * kEmbedding * sizeof(float),
                                    cudaMemcpyDeviceToHost, data.stream);
                }
                if (cudaStreamSynchronize(data.stream) != cudaSuccess) return false;
            }
            // CPU MoE はエキスパート単位で丸ごと（gate/up → down まで）投入し、
            // GPU エキスパート／共有専門家とオーバーラップさせる。wait はまだしない。
            // ホスト同期経路では main thread 上で準備・投入する。
            if (cpu_moe_active) {
                cpu_input_q8.resize(nt * 20);
                for (uint32_t token = 0; token < nt; ++token) {
                    cpu::quantize_q8_k(data.pinned_cur + token * kEmbedding,
                                       cpu_input_q8.data() + token * 20, 20);
                }
                cpu_requests.clear();
                cpu_slots.clear();
                cpu_mid.resize(nt * 6 * 9);
                for (uint32_t token = 0; token < nt; ++token) {
                    std::fill(cpu_output.data() + token * kEmbedding,
                              cpu_output.data() + (token + 1) * kEmbedding, 0.0f);
                }
                for (uint32_t token = 0; token < nt; ++token) {
                    for (uint32_t k = 0; k < 6; ++k) {
                        const uint32_t id = static_cast<uint32_t>(data.pinned_top_ids[token * 6 + k]);
                        const auto & expert = weights->expert(layer, id);
                        if (expert.location != ExpertLocation::Cpu) continue;
                        CpuMoeRequest request;
                        request.gate = expert.host_gate;
                        request.up = expert.host_up;
                        request.down = expert.host_down;
                        request.gate_type = static_cast<quant::QuantType>(gate_info->type);
                        request.up_type = static_cast<quant::QuantType>(up_info->type);
                        request.down_type = static_cast<quant::QuantType>(down_info->type);
                        request.input = cpu_input_q8.data() + token * 20;
                        request.input_blocks = 20;
                        request.activation = cpu_activation.data() + (token * 6 + k) * kExpertFfn;
                        request.mid_blocks = 9;
                        request.gate_rows = kExpertFfn;
                        request.down_rows = kEmbedding;
                        request.weight = data.pinned_top_weights[token * 6 + k];
                        request.timeout = nullptr;
                        const size_t slot = cpu_requests.size();
                        request.mid = cpu_mid.data() + slot * 9;
                        request.output = cpu_expert_out.data() + (token * 6 + k) * kEmbedding;
                        // row_begin/row_end は 0 のまま（チャンク分割なし）にして、
                        // submit_full_experts が gate/up と down を 1 回で完走できるようにする。
                        cpu_requests.push_back(request);
                        cpu_slots.push_back(token * 6 + k);
                    }
                }
                if (!cpu_requests.empty()) {
                    cpu_pool.submit_full_experts(cpu_requests);
                }
            }
        }

        data.stage = "GPU experts";
        if (flags.device_moe) {
            // ws.cur の q8_K を作り、384 エキスパート・デバイステーブルで
            // GPU 所有分をまとめて実行する。
            // hidden 量子化 → gate-up → 中間量子化 → down の区間を分離計時する。
            if (!launch_quantize_q8_K(ws.cur, ws.q8_k_input, kEmbedding, nt, data.stream)) return false;
            mark(data, ProfileSection::MOE_GPU_GATE_UP);
            auto & profiler = profilers[data.rank];
            const size_t sub_cursor = profiler.cursor;
            cudaEvent_t * sub_events = nullptr;
            const bool have_sub_events = profiling &&
                (sub_cursor + 3 < profiler.events.size()) &&
                (sub_cursor + 3 <= profiler.sections.size());
            if (have_sub_events) sub_events = &profiler.events[sub_cursor];
            if (!launch_moe_gpu_routed(ws.top_ids, ws.top_weights, ws.cur, ws.q8_k_input,
                                       expert_tables[rank][layer], ws.moe_partial,
                                       ws.moe_act, ws.moe_act_q8k, nt,
                                       rank, data.stream, sub_events)) return false;
            if (profiling && have_sub_events) {
                // launcher が記録した 3 イベント（gate-up / mid-q / down の
                // 区切り）に対応するセクションを合わせる。
                profiler.sections[sub_cursor + 0] = static_cast<uint8_t>(ProfileSection::MOE_GPU_MID_Q);
                profiler.sections[sub_cursor + 1] = static_cast<uint8_t>(ProfileSection::MOE_GPU_DOWN);
                profiler.sections[sub_cursor + 2] = static_cast<uint8_t>(ProfileSection::MOE_GPU_DOWN);
                profiler.cursor = sub_cursor + 3;
            }
        } else {
            std::vector<uint8_t> seen(384, 0);
            // 重みステージは 1 レイヤー内の top スロットごとに別領域を使う。
            // ホストループ経路は各レイヤー頭で router 同期があるため、次レイヤーで
            // 上書きする前に前レイヤーの H2D は完了している。
            for (size_t slot = 0; slot < top_count; ++slot) {
                const uint32_t id = static_cast<uint32_t>(data.pinned_top_ids[slot]);
                const auto & expert = weights->expert(layer, id);
                if (seen[id] || expert.location != (rank == 0 ? ExpertLocation::Gpu0 : ExpertLocation::Gpu1)) continue;
                seen[id] = 1;
                auto gate = expert_descriptor(*gate_info, expert, false, rank);
                auto up = expert_descriptor(*up_info, expert, false, rank);
                up.data = expert.device_up;
                auto down = expert_descriptor(*down_info, expert, true, rank);
                data.stage = "GPU expert gate";
                if (!gemv(gate, ws.cur, ws.expert_gate, nt, data)) return false;
                data.stage = "GPU expert up";
                if (!gemv(up, ws.cur, ws.expert_up, nt, data)) return false;
                data.stage = "GPU expert Q2";
                if (!launch_q2_swiglu(ws.expert_gate, ws.expert_up, ws.expert_activation,
                                      nt * kExpertFfn, data.stream)) return false;
                data.stage = "GPU expert down";
                if (!gemv(down, ws.expert_activation, ws.expert_down, nt, data)) return false;
                float * staged_weights = data.pinned_expert_weights + slot * nt;
                std::fill(staged_weights, staged_weights + nt, 0.0f);
                for (uint32_t token = 0; token < nt; ++token) {
                    for (uint32_t k = 0; k < 6; ++k) {
                        if (static_cast<uint32_t>(data.pinned_top_ids[token * 6 + k]) == id) {
                            staged_weights[token] = data.pinned_top_weights[token * 6 + k];
                        }
                    }
                }
                cudaMemcpyAsync(ws.expert_weights, staged_weights, nt * sizeof(float),
                                cudaMemcpyHostToDevice, data.stream);
                data.stage = "GPU expert accumulate";
                if (!launch_accumulate_weighted(ws.expert_down, ws.expert_weights, ws.moe_partial,
                                                kEmbedding, nt, data.stream)) return false;
            }
        }

        if (nt == 1) {
            dump_debug("moe_local-" + std::to_string(layer) + "-gpu" + std::to_string(rank),
                       ws.moe_partial, kEmbedding);
        }
        mark(data, ProfileSection::SHEXP);
        data.stage = "shared expert";
        const auto * shared_gate = get("ffn_gate_shexp.weight");
        const auto * shared_up = get("ffn_up_shexp.weight");
        const auto * shared_down = get("ffn_down_shexp.weight");
        if (nt == 1 && layer == 0 && flags.dump_weight) {
            dump_debug("shared_gate_w-" + std::to_string(rank),
                       reinterpret_cast<const float *>(shared_gate->data),
                       static_cast<size_t>(shared_gate->row_bytes) * 2 / sizeof(float));
        }
        if (!shared_gate || !shared_up || !shared_down ||
            !gemv(*shared_gate, ws.cur, ws.shared_gate, nt, data) ||            !gemv(*shared_up, ws.cur, ws.shared_up, nt, data) ||
            !launch_q2_swiglu(ws.shared_gate, ws.shared_up, ws.shared_activation,
                              nt * static_cast<size_t>(shared_gate->ne[1]), data.stream) ||
            !gemv(*shared_down, ws.shared_activation, ws.shared_partial, nt, data)) return false;
        if (nt == 1) {
            const size_t shared_rows = static_cast<size_t>(shared_gate->ne[1]);
            dump_debug("shared_gate-" + std::to_string(layer) + "-gpu" + std::to_string(rank),
                       ws.shared_gate, shared_rows);
            dump_debug("shared_act-" + std::to_string(layer) + "-gpu" + std::to_string(rank),
                       ws.shared_activation, shared_rows);
        }
        if (nt == 1) {
            dump_debug("shared_local-" + std::to_string(layer) + "-gpu" + std::to_string(rank),
                       ws.shared_partial, kEmbedding);
        }
        cudaMemsetAsync(ws.ffn_partial, 0, nt * kEmbedding * sizeof(float), data.stream);
        // pinned_ones は内容が常に 1.0f なので、転送が完了する前に書き換わっても
        // 値は同一。同一 stream 上の小さな H2D として非同期に投入する。
        cudaMemcpyAsync(ws.expert_weights, data.pinned_ones, nt * sizeof(float),
                        cudaMemcpyHostToDevice, data.stream);
        if (!launch_accumulate_weighted(ws.moe_partial, ws.expert_weights, ws.ffn_partial,
                                        kEmbedding, nt, data.stream) ||
            !launch_accumulate_weighted(ws.shared_partial, ws.expert_weights, ws.ffn_partial,
                                        kEmbedding, nt, data.stream)) return false;
        data.stage = "CPU MoE";
        if (cpu_moe_active) {
            // GPU ローカル FFN（MOE_GPU + SHEXP）完了時刻を記録。CPU MoE の完了を
            // 待ってから GPU に結果を返すまでの区間 = 露出 CPU 遅延。
            mark(data, ProfileSection::MOE_CPU_EXPOSURE);
            if (parallel_cpu) {
                // 専用ホストスレッドが CPU 経路を完了した時点で待つ（cpu_ready 記録済み）。
                if (!cpu_host_wait_done()) {
                    set_error(cpu_host_error.empty() ? "CPU MoE failed" : cpu_host_error);
                    return false;
                }
                if (cpu_host_slots > 0) {
                    // compute stream は cpu_ready（pinned H2D 完了）を待ってから加算する。
                    cudaStreamWaitEvent(data.stream, cpu_ready_event, 0);
                    // CPU MoE 結果の GPU 到着時刻（H2D 完了）を記録。
                    mark(data, ProfileSection::MOE_CPU);
                    if (nt == 1) {
                        dump_debug("cpu_local-" + std::to_string(layer), ws.cpu_partial, kEmbedding);
                    }
                    if (!launch_accumulate_weighted(ws.cpu_partial, ws.expert_weights, ws.ffn_partial,
                                                    kEmbedding, nt, data.stream)) return false;
                }
                // スロット 0 個（GPU 所有のみ）なら合流・戻り H2D・加算をすべてスキップする。
            } else {
                // ホスト同期経路: 従来どおり main thread で完了を待ち、
                // その後 k=0..5 の固定順で加算して H2D する（決定性維持）。
                if (cpu_slots.empty()) {
                    // 当該層に CPU スロットがなければ合流・戻り H2D・加算をスキップする。
                } else {
                    // submit_full_experts は router 直後に投入済み。ここで初めて完了を待ち、
                    // その後 k=0..5 の固定順で加算して H2D する（決定性維持）。
                    if (!cpu_pool.wait_idle()) {
                        set_error("CPU MoE timeout");
                        return false;
                    }
                    // k=0..5 の固定順加算は従来どおり（決定性維持）。
                    // 投入済みスロットのみを走査する（未投入スロットは書き込みも加算もしない）。
                    for (const uint32_t slot : cpu_slots) {
                        const uint32_t token = slot / 6;
                        const float * source = cpu_expert_out.data() + static_cast<size_t>(slot) * kEmbedding;
                        float * destination = cpu_output.data() + static_cast<size_t>(token) * kEmbedding;
                        for (size_t i = 0; i < kEmbedding; ++i) destination[i] += source[i];
                    }
                    cudaMemcpyAsync(ws.cpu_partial, cpu_output.data(), cpu_output.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, data.stream);
                    // CPU MoE 結果の GPU 到着時刻（H2D 完了）を記録。
                    mark(data, ProfileSection::MOE_CPU);
                    if (nt == 1) {
                        dump_debug("cpu_local-" + std::to_string(layer), ws.cpu_partial, kEmbedding);
                    }
                    if (!launch_accumulate_weighted(ws.cpu_partial, ws.expert_weights, ws.ffn_partial,
                                                    kEmbedding, nt, data.stream)) return false;
                }
            }
        }
        mark(data, ProfileSection::AR2);
        data.stage = "FFN AllReduce";
        if (!data.allreduce->launch(ws.ffn_partial, ws.ffn_output, nt * kEmbedding,
                                    layer * 2 + 1, data.stream) ||
            !launch_hc_post(ws.ffn_output, ws.residual, ws.post[1], ws.comb[1],
                            ws.inp_l[output_buffer], kEmbedding, nt, data.stream)) return false;
        if (rank == 0 && (nt == 1 || dump_all_tokens)) {
            dump_debug("ffn_out-" + std::to_string(layer), ws.ffn_output, kEmbedding);
            dump_debug("l_out-" + std::to_string(layer), ws.inp_l[output_buffer],
                       4 * kEmbedding);
        }
        cudaMemcpyAsync(ws.pre_prev[0], ws.pre[1], nt * 4 * sizeof(float),
                        cudaMemcpyDeviceToDevice, data.stream);
        (void) position;
        return true;
    }

    // token embedding → 40 層 → 出力ヘッド。head_graph=false はグラフキャプチャ用で、
    // 出力ヘッドも同じ stream にそのまま積む（ヘッド単体グラフは使わない）。
    bool run_body(uint32_t rank, uint32_t nt, uint32_t position, bool bucketed,
                  bool head_graph) {
        auto & data = ranks[rank];
        auto & ws = data.workspace;
        cudaSetDevice(data.rank);
        mark(data, ProfileSection::EMB);
        data.stage = "token embedding";
        const DeviceTensor * token0 = weights->global_tensor(0, "token_embd.weight");
        const DeviceTensor * token1 = weights->global_tensor(1, "token_embd.weight");
        if (!token0 || !token1 ||
            !launch_token_embedding(*token0, *token1, ws.tokens, ws.embedding, nt, data.stream)) {
            return false;
        }
        repeat_embedding_kernel<<<static_cast<unsigned int>((nt * 4 * kEmbedding + 255) / 256),
                                  256, 0, data.stream>>>(ws.embedding, ws.inp_l[0], kEmbedding, nt);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (nt == 1) {
            dump_debug("hc_init-gpu" + std::to_string(rank), ws.inp_l[0], 4 * kEmbedding);
            if (rank == 0) dump_debug("token_embed", ws.embedding, kEmbedding);
        }
        for (uint32_t layer = 0; layer < kLayerCount; ++layer) {
            if (!run_layer(layer, rank, nt, position, bucketed)) return false;
        }
        data.quantized_input_cache = nullptr;
        mark(data, ProfileSection::OUT);
        data.stage = "output head";
        const uint32_t final_buffer = 1u - (39u & 1u);
        const auto * output_norm = weights->global_tensor(rank, "output_norm.weight");
        const auto * output = weights->global_tensor(rank, "output.weight");
        if (!output_norm || !output) return false;
        const auto launch_head = [&]() -> bool {
            return launch_hc_pre(ws.inp_l[final_buffer], ws.pre_prev[0], ws.cur,
                                 kEmbedding, nt, data.active_stream) &&
                   launch_rms_norm(ws.cur, reinterpret_cast<const float *>(output_norm->data),
                                   ws.cur, kEmbedding, nt, metadata.norm_eps, data.active_stream) &&
                   gemv(*output, ws.cur, ws.local_logits, nt, data);
        };
        if (head_graph && options.use_graph) {
            if (data.output_exec == nullptr) {
                data.active_stream = data.graph_stream;
                const bool captured =
                    cudaStreamBeginCapture(data.graph_stream, cudaStreamCaptureModeRelaxed) == cudaSuccess &&
                    launch_head() &&
                    cudaStreamEndCapture(data.graph_stream, &data.output_graph) == cudaSuccess &&
                    cudaGraphInstantiate(&data.output_exec, data.output_graph, nullptr, nullptr, 0) ==
                        cudaSuccess;
                data.active_stream = data.stream;
                if (!captured) {
                    set_error("output head graph capture failed");
                    return false;
                }
            }
            if (cudaGraphLaunch(data.output_exec, data.stream) != cudaSuccess) {
                set_error("output head graph replay failed");
                return false;
            }
        } else if (!launch_head()) {
            return false;
        }
        if (rank == 0 && nt == 1) dump_debug("output_hidden", ws.cur, kEmbedding);
        mark(data, ProfileSection::COUNT);
        return true;
    }

    // 40 層グラフをキャプチャして差し替える。失敗したら layer_graph_failed を立て、
    // 以降は通常経路だけを使う（リトライしない）。キャプチャ中はカーネルが
    // 実行されないので、P2P allreduce も「起動の記録」だけになる。
    bool capture_layer_graph(uint32_t rank, uint32_t nt, uint32_t position,
                             const std::array<uint32_t, kLayerCount> & buckets) {
        auto & data = ranks[rank];
        cudaSetDevice(data.rank);
        const auto fail = [&](const char * reason) {
            data.layer_graph_failed = true;
            data.layer_graph_nt = 0;
            data.layer_graph_buckets = {};
            std::fprintf(stderr, "[v2-graph] GPU %d 40-layer graph disabled: %s\n",
                         data.rank, reason);
            return false;
        };
        // 前回 forward は同期済みだが、キャプチャ開始前に明示的に待つ。
        if (cudaStreamSynchronize(data.stream) != cudaSuccess) {
            (void) cudaGetLastError();
            return fail("stream sync before capture");
        }
        if (data.layer_exec != nullptr) {
            cudaGraphExecDestroy(data.layer_exec);
            data.layer_exec = nullptr;
        }
        if (data.layer_graph != nullptr) {
            cudaGraphDestroy(data.layer_graph);
            data.layer_graph = nullptr;
        }
        data.active_stream = data.stream;
        cudaGraph_t graph = nullptr;
        bool ok = cudaStreamBeginCapture(data.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        if (ok) ok = run_body(rank, nt, position, true, false);
        if (!ok) {
            // 失敗しても必ず EndCapture してキャプチャ状態を解除する。
            cudaGraph_t aborted = nullptr;
            (void) cudaStreamEndCapture(data.stream, &aborted);
            if (aborted != nullptr) cudaGraphDestroy(aborted);
            (void) cudaStreamSynchronize(data.stream);
            (void) cudaGetLastError();
            data.active_stream = data.stream;
            return fail("capture body failed");
        }
        if (cudaStreamEndCapture(data.stream, &graph) != cudaSuccess || graph == nullptr) {
            if (graph != nullptr) cudaGraphDestroy(graph);
            (void) cudaGetLastError();
            data.active_stream = data.stream;
            return fail("cudaStreamEndCapture failed");
        }
        cudaGraphExec_t exec = nullptr;
        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess || exec == nullptr) {
            if (exec != nullptr) cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            (void) cudaGetLastError();
            data.active_stream = data.stream;
            return fail("cudaGraphInstantiate failed");
        }
        data.active_stream = data.stream;
        data.layer_graph = graph;
        data.layer_exec = exec;
        data.layer_graph_nt = nt;
        data.layer_graph_buckets = buckets;
        ++data.layer_graph_captures;
        if (data.layer_graph_captures == 1) {
            std::fprintf(stderr,
                         "[v2-graph] GPU %d captured 40-layer graph (nt=%u, first layer bucket=%u, "
                         "granularity=%u)\n",
                         data.rank, nt, buckets[0], visible_granularity);
        }
        return true;
    }

    // グラフ再実行。失敗したらグラフを捨てて通常経路へ戻す（ハングさせない）。
    bool replay_layer_graph(uint32_t rank) {
        auto & data = ranks[rank];
        cudaSetDevice(data.rank);
        if (cudaGraphLaunch(data.layer_exec, data.stream) == cudaSuccess) return true;
        (void) cudaStreamSynchronize(data.stream);
        (void) cudaGetLastError();
        std::fprintf(stderr, "[v2-graph] GPU %d 40-layer graph launch failed: falling back\n",
                     data.rank);
        data.layer_graph_failed = true;
        if (data.layer_exec != nullptr) {
            cudaGraphExecDestroy(data.layer_exec);
            data.layer_exec = nullptr;
        }
        if (data.layer_graph != nullptr) {
            cudaGraphDestroy(data.layer_graph);
            data.layer_graph = nullptr;
        }
        data.layer_graph_nt = 0;
        data.layer_graph_buckets = {};
        return false;
    }

    bool run_rank(uint32_t rank, uint32_t nt, uint32_t position) {
        auto & data = ranks[rank];
        cudaSetDevice(data.rank);
        // 40 層グラフは「GPU のみ・CPU MoE 無効・ホスト MoE 無効・プロファイル無効・
        // ダンプ/注入なし」のときだけ使う。プロファイラはグラフ内の区間を測れない
        // ため、profiling 有効時は従来経路（出力ヘッド単体グラフ）を維持する。
        // KV 容量が丸め単位の倍数でない場合は indexer のグリッドが容量を超えうるので
        // グラフを使わない（通常は 256 の倍数なので該当しない）。
        const bool graph_eligible =
            options.use_graph && !options.enable_cpu_moe && flags.device_moe &&
            !profiling && flags.dump_dir.empty() && !flags.inject_enabled &&
            kv_layout.csa_cells % visible_granularity == 0 &&
            kv_layout.hca_cells % visible_granularity == 0;
        if (!graph_eligible || data.layer_graph_failed) {
            return run_body(rank, nt, position, false, true);
        }
        std::array<uint32_t, kLayerCount> buckets{};
        for (uint32_t layer = 0; layer < kLayerCount; ++layer) {
            buckets[layer] = align_visible(
                visible_for(indexer_owner(layer).ratio, position, nt));
        }
        // 初回 forward は暖機（遅延初期化やキャッシュを通常経路で済ませる）。
        if (!data.layer_graph_warm) {
            data.layer_graph_warm = true;
            return run_body(rank, nt, position, false, true);
        }
        if (data.layer_exec != nullptr && data.layer_graph_nt == nt &&
            data.layer_graph_buckets == buckets) {
            if (replay_layer_graph(rank)) return true;
            return run_body(rank, nt, position, false, true);
        }
        if (!capture_layer_graph(rank, nt, position, buckets)) {
            // キャプチャ失敗は致命的ではない。同じ forward を通常経路でやり直す。
            return run_body(rank, nt, position, false, true);
        }
        if (replay_layer_graph(rank)) return true;
        return run_body(rank, nt, position, false, true);
    }

    bool forward(const std::vector<uint32_t> & tokens, uint32_t position,
                 DecodeResult & result) {
        if (!initialized) {
            error = "DecodeEngine is not initialized";
            return false;
        }
        if (tokens.empty() || tokens.size() > 8) {
            error = "DecodeEngine supports nt=1..8";
            return false;
        }
        if (static_cast<size_t>(position) + tokens.size() > options.max_seq_len) {
            error = "DecodeEngine position exceeds max_seq_len";
            return false;
        }
        error.clear();
        const uint32_t nt = static_cast<uint32_t>(tokens.size());
        dump_position = position;
        dump_nt = nt;
        dump_all_tokens = flags.dump_nt4;
        std::vector<int64_t> positions(nt);
        for (uint32_t i = 0; i < nt; ++i) positions[i] = static_cast<int64_t>(position + i);
        if (!prepare_engram(tokens)) return false;
        // Sequence must keep increasing across forward calls: the peer wait uses a
        // monotonic counter, so each step reserves calls_per_step (80) values.
        const uint32_t step = step_sequence;
        step_sequence += 80;
        for (auto & rank : ranks) {
            cudaSetDevice(rank.rank);
            cudaMemcpyAsync(rank.workspace.tokens, tokens.data(), nt * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, rank.stream);
            cudaMemcpyAsync(rank.workspace.positions, positions.data(), nt * sizeof(int64_t),
                            cudaMemcpyHostToDevice, rank.stream);
            if (!rank.allreduce->set_step(step, rank.stream)) {
                error = "P2P step update failed";
                return false;
            }
        }
        std::array<bool, 2> ok = {true, true};
        std::thread worker0([&]() { ok[0] = run_rank(0, nt, position); });
        std::thread worker1([&]() { ok[1] = run_rank(1, nt, position); });
        worker0.join();
        worker1.join();
        for (auto & rank : ranks) {
            cudaSetDevice(rank.rank);
            const cudaError_t status = cudaStreamSynchronize(rank.stream);
            if (status != cudaSuccess) {
                error = std::string("CUDA sync failed: ") + cudaGetErrorString(status);
                std::fprintf(stderr, "[v2-diag] sync fail rank=%u gpu=%d layer=%u stage=%s err=%s\n",
                             rank.rank, rank.rank, rank.layer, rank.stage.c_str(), error.c_str());
                return false;
            }
        }
        if (!ok[0] || !ok[1]) {
            const uint32_t failed = !ok[0] ? 0 : 1;
            std::fprintf(stderr, "[v2-diag] rank %u (GPU %d) failed at layer %u stage %s\n",
                         failed, ranks[failed].rank, ranks[failed].layer,
                         ranks[failed].stage.c_str());
            if (error.empty()) {
                error = "Decode failed on GPU " + std::to_string(failed) +
                        " at layer " + std::to_string(ranks[failed].layer) +
                        " / " + ranks[failed].stage;
            }
            return false;
        }
        for (auto & rank : ranks) {
            if (rank.allreduce->timeout_flag()) {
                error = "P2P AllReduce timeout";
                return false;
            }
            int32_t timeout = 0;
            cudaMemcpy(&timeout, rank.workspace.timeout_flag, sizeof(timeout), cudaMemcpyDeviceToHost);
            if (timeout != 0) {
                error = "CPU MoE mailbox timeout";
                return false;
            }
        }
        // 厳密比較テスト用の選択 KV ID エクスポート（opt-in）。rank 0 の topk_cache を
        // そのまま取り出す。[layer] -> [slot * nt + token] の int32 平坦配列。
        // 未使用の層（layer<2 は indexer 未実行）は空配列。
        if (options.export_selected) {
            auto & rank0 = ranks[0];
            result.selected_kv_ids.assign(kLayerCount, {});
            for (uint32_t layer = 0; layer < kLayerCount; ++layer) {
                if (layer < 2) continue;
                const IndexerOwner owner = indexer_owner(layer);
                const size_t stride = static_cast<size_t>(nt) * 512;
                std::vector<int32_t> ids(stride);
                cudaSetDevice(rank0.rank);
                if (cudaMemcpy(ids.data(), rank0.workspace.topk_cache[owner.topk_slot],
                               stride * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    set_error("selected KV export failed");
                    return false;
                }
                result.selected_kv_ids[layer] = ids;
            }
        }
        std::array<std::vector<float>, 2> local;
        for (uint32_t rank = 0; rank < 2; ++rank) {
            const size_t vocab = static_cast<size_t>(weights->global_tensor(rank, "output.weight")->ne[1]);
            local[rank].resize(nt * vocab);
            cudaSetDevice(static_cast<int>(rank));
            cudaMemcpy(local[rank].data(), ranks[rank].workspace.local_logits,
                       local[rank].size() * sizeof(float), cudaMemcpyDeviceToHost);
        }
        result.token_ids = tokens;
        result.logits.resize(nt * kVocabSize);
        size_t offset1 = static_cast<size_t>(weights->global_tensor(0, "output.weight")->ne[1]);
        for (uint32_t token = 0; token < nt; ++token) {
            std::copy_n(local[0].data() + token * offset1, offset1,
                        result.logits.data() + token * kVocabSize);
            std::copy_n(local[1].data() + token * (kVocabSize - offset1), kVocabSize - offset1,
                        result.logits.data() + token * kVocabSize + offset1);
        }
        cpu_timing_tokens += nt;
        finalize_profile(nt);
        result.forward_ms = 0.0;
        return true;
    }
};

DecodeEngine::DecodeEngine() = default;

DecodeEngine::~DecodeEngine() = default;

bool DecodeEngine::initialize(const GgufLoader & loader, const ModelWeights & weights,
                              const DecodeOptions & options) {
    impl_ = std::make_unique<Impl>();
    return impl_->initialize(loader, weights, options);
}

bool DecodeEngine::forward(const std::vector<uint32_t> & tokens, uint32_t position,
                           DecodeResult & result) {
    return impl_ != nullptr && impl_->forward(tokens, position, result);
}

CpuTimingReport DecodeEngine::cpu_timing() const {
    CpuTimingReport result;
    if (impl_ == nullptr) return result;
    result.s1_router_to_copy_done = impl_->cpu_timing_s1;
    result.s2_input_prep = impl_->cpu_timing_s2;
    result.s3_wakeup = impl_->cpu_timing_s3;
    result.s6_host_accumulate_h2d = impl_->cpu_timing_s6_host;
    result.wall_span = impl_->cpu_timing_wall;
    result.experts = impl_->cpu_timing_experts;
    result.bytes = impl_->cpu_timing_bytes;
    result.batches = impl_->cpu_timing_batches;
    const auto pool_timing = impl_->cpu_pool.timing();
    result.s4_gate_sum = static_cast<double>(pool_timing.gate_ns) / 1e6;
    result.s5_mid_sum = static_cast<double>(pool_timing.mid_ns) / 1e6;
    result.s6_down_sum = static_cast<double>(pool_timing.down_ns) / 1e6;
    result.tokens = impl_->cpu_timing_tokens;
    return result;
}

const ProfileData & DecodeEngine::profile() const {
    static const ProfileData empty;
    return impl_ != nullptr ? impl_->profile_data : empty;
}

bool DecodeEngine::reset_profile() {
    if (impl_ == nullptr) return false;
    impl_->profile_data = ProfileData{};
    for (auto & profiler : impl_->profilers) profiler.cursor = 0;
    return true;
}

bool DecodeEngine::reset_sequence() {
    if (impl_ == nullptr) return false;
    impl_->token_history.clear();
    for (auto & cache : impl_->kv_cache) {
        if (!cache.clear()) {
            impl_->set_error("KV cache clear failed");
            return false;
        }
    }
    for (auto & data : impl_->ranks) {
        if (cudaSetDevice(data.rank) != cudaSuccess) {
            impl_->set_error("KV reset device select failed");
            return false;
        }
        for (auto * topk : data.workspace.topk_cache) {
            if (topk == nullptr ||
                // 0xFF で塗ると int32 解釈では -1（= 未選択）。明示的に -1 を書くのは
                // グラフキャプチャ時の再フィル不可を避け、既存コードと同じ stream 経路で行う。
                cudaMemsetAsync(topk, 0xFF, 512 * 8 * sizeof(int32_t), data.stream) != cudaSuccess ||
                cudaStreamSynchronize(data.stream) != cudaSuccess) {
                impl_->set_error("top-k cache clear failed");
                return false;
            }
        }
    }
    return true;
}

const std::string & DecodeEngine::error() const {
    static const std::string empty;
    return impl_ != nullptr ? impl_->error : empty;
}

} // namespace ds41
