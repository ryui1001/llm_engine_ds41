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
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ds41 {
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
    float * ffn_partial = nullptr;
    float * ffn_output = nullptr;
    float * cpu_partial = nullptr;
    __half * raw_gather = nullptr;
    float * raw_mask = nullptr;
    float * local_logits = nullptr;
    int32_t * timeout_flag = nullptr;

    void layout(BumpAllocator & allocator, uint32_t nt, uint32_t local_heads,
                uint32_t local_groups, size_t local_vocab) {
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
        ffn_partial = allocator.allocate<float>(8 * kEmbedding);
        ffn_output = allocator.allocate<float>(8 * kEmbedding);
        cpu_partial = allocator.allocate<float>(8 * kEmbedding);
        raw_gather = allocator.allocate<__half>(8 * kRawCells * kHeadDim);
        raw_mask = allocator.allocate<float>(kRawCells * 8);
        local_logits = allocator.allocate<float>(8 * local_vocab);
        timeout_flag = allocator.allocate<int32_t>(1);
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
    std::vector<int32_t> host_top_ids;
    std::vector<float> host_top_weights;
    std::string stage;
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

const DeviceTensor * fixed(const ModelWeights & weights, uint32_t layer, uint32_t rank,
                           const std::string & name) {
    return weights.fixed_tensor(layer, rank, name);
}

DeviceTensor expert_descriptor(const TensorInfo & source, const ExpertRef & expert,
                               bool down, uint32_t rank) {
    DeviceTensor descriptor;
    descriptor.source = &source;
    descriptor.rank = rank;
    if (down) {
        descriptor.data = expert.device_down;
        descriptor.ne = {source.ne[0], source.ne[1], 1, 1};
        descriptor.row_bytes = source.row_bytes;
        descriptor.nbytes = descriptor.row_bytes * static_cast<size_t>(source.ne[1]);
    } else {
        descriptor.data = expert.device_gate;
        descriptor.ne = {source.ne[0], source.ne[1], 1, 1};
        descriptor.row_bytes = source.row_bytes;
        descriptor.nbytes = descriptor.row_bytes * static_cast<size_t>(source.ne[1]);
    }
    return descriptor;
}

} // namespace

struct DecodeEngine::Impl {
    const GgufLoader * loader = nullptr;
    const ModelWeights * weights = nullptr;
    DecodeOptions options;
    DeepSeek41Metadata metadata;
    Dsv4KvLayout kv_layout;
    std::array<RankData, 2> ranks;
    CpuMoePool cpu_pool;
    std::vector<float> cpu_input;
    std::vector<float> cpu_hidden;
    std::vector<quant::block_q8_K> cpu_input_q8;
    std::vector<quant::block_q8_K> cpu_mid;
    std::vector<float> cpu_output;
    std::vector<CpuMoeRequest> cpu_requests;
    uint64_t * request_sequence = nullptr;
    uint64_t * done_sequence = nullptr;
    uint64_t mailbox_sequence = 0;
    uint32_t step_sequence = 0;
    std::string error;
    std::mutex error_mutex;
    bool initialized = false;

    ~Impl() {
        cpu_pool.stop();
        if (request_sequence != nullptr) cudaFreeHost(request_sequence);
        if (done_sequence != nullptr) cudaFreeHost(done_sequence);
        for (auto & rank : ranks) {
            if (rank.allocator.base != nullptr) {
                cudaSetDevice(rank.rank);
                cudaFree(rank.allocator.base);
                rank.allocator.base = nullptr;
            }
            if (rank.stream != nullptr) cudaStreamDestroy(rank.stream);
        }
    }

    void set_error(const std::string & message) {
        std::lock_guard<std::mutex> lock(error_mutex);
        error = message;
    }

    bool initialize(const GgufLoader & loader_value, const ModelWeights & weights_value,
                    const DecodeOptions & options_value) {
        loader = &loader_value;
        weights = &weights_value;
        options = options_value;
        error.clear();
        if (options.max_seq_len == 0 || options.max_seq_len > 204800 ||
            options.cpu_threads == 0 || options.cpu_threads > 64) {
            error = "invalid DecodeOptions";
            return false;
        }
        try {
            metadata = read_metadata(loader_value);
        } catch (const std::exception & exception) {
            error = exception.what();
            return false;
        }
        kv_layout = ds41::kv_layout(Dsv4KvConfig{static_cast<uint32_t>(options.max_seq_len)});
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
            BumpAllocator sizing;
            RankWorkspace layout;
            layout.layout(sizing, 8, static_cast<uint32_t>(query->ne[1] / kHeadDim),
                          static_cast<uint32_t>(groups->ne[2]), local_vocab[rank]);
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
            if (cudaSetDevice(data.rank) != cudaSuccess || cudaStreamCreate(&data.stream) != cudaSuccess) {
                error = "Decode stream init failed";
                return false;
            }
            data.allocator.capacity = kWorkspaceLimit;
            data.allocator.used = workspace_bytes[rank];
            if (cudaMalloc(&data.allocator.base, workspace_bytes[rank]) != cudaSuccess) {
                error = "Decode workspace allocation failed";
                return false;
            }
            BumpAllocator actual = data.allocator;
            actual.used = 0;
            const auto * query = weights_value.fixed_tensor(0, rank, "attn_q_b.weight");
            const auto * groups = weights_value.fixed_tensor(0, rank, "attn_output_a.weight");
            data.workspace.layout(actual, 8, static_cast<uint32_t>(query->ne[1] / kHeadDim),
                                  static_cast<uint32_t>(groups->ne[2]), local_vocab[rank]);
            if (cudaMemsetAsync(data.workspace.ones_hc, 0, 4 * kEmbedding * sizeof(float),
                                data.stream) != cudaSuccess) {
                error = "workspace init failed";
                return false;
            }
            std::vector<float> ones(4 * kEmbedding, 1.0f);
            if (cudaMemcpyAsync(data.workspace.ones_hc, ones.data(), ones.size() * sizeof(float),
                                cudaMemcpyHostToDevice, data.stream) != cudaSuccess) {
                error = "workspace ones copy failed";
                return false;
            }
        }
        for (uint32_t rank = 0; rank < 2; ++rank) {
            // KV cache owns its stream; DecodeEngine uses the rank stream for kernels.
            if (!ranks[rank].allreduce || !ranks[rank].allocator.base) {
                error = "rank workspace missing";
                return false;
            }
        }
        // KV buffers are allocated in forward setup below through the engine-owned cache.
        // This placeholder is replaced in Task 9 when the full KV path is connected.
        initialized = true;
        if (options.enable_cpu_moe && !cpu_pool.start(options.cpu_threads)) {
            error = "CPU MoE pool start failed";
            return false;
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

    bool run_layer0(uint32_t rank, uint32_t nt, uint32_t position) {
        auto & data = ranks[rank];
        auto & ws = data.workspace;
        cudaSetDevice(data.rank);
        const auto layer_prefix = std::string("blk.0.");
        const auto get = [&](const std::string & name) -> const DeviceTensor * {
            return fixed(*weights, 0, rank, name);
        };
        data.stage = "token embedding";
        const DeviceTensor * token0 = weights->global_tensor(0, "token_embd.weight");
        const DeviceTensor * token1 = weights->global_tensor(1, "token_embd.weight");
        if (!token0 || !token1 || !launch_token_embedding(*token0, *token1, ws.tokens,
                                                          ws.embedding, nt, data.stream)) {
            set_error("token embedding failed");
            return false;
        }
        repeat_embedding_kernel<<<static_cast<unsigned int>((nt * 4 * kEmbedding + 255) / 256),
                                  256, 0, data.stream>>>(ws.embedding, ws.inp_l[0], kEmbedding, nt);
        if (cudaGetLastError() != cudaSuccess) return false;

        data.stage = "attention HC";
        cudaMemcpyAsync(ws.residual, ws.inp_l[0], nt * 4 * kEmbedding * sizeof(float),
                        cudaMemcpyDeviceToDevice, data.stream);
        if (!launch_rms_norm(ws.inp_l[0], ws.ones_hc, ws.flat, 4 * kEmbedding, nt,
                             metadata.norm_eps, data.stream)) return false;
        const auto * hc_attn = get("hc_attn_fn.weight");
        const auto * hc_attn_scale = get("hc_attn_scale.weight");
        const auto * hc_attn_base = get("hc_attn_base.weight");
        if (!hc_attn || !hc_attn_scale || !hc_attn_base ||
            !launch_hc_mixes(ws.flat, *hc_attn, reinterpret_cast<const float *>(hc_attn_scale->data),
                             reinterpret_cast<const float *>(hc_attn_base->data), ws.mixes[0], nt,
                             data.stream) ||
            !launch_hc_activation(ws.mixes[0], reinterpret_cast<const float *>(hc_attn_scale->data),
                                  reinterpret_cast<const float *>(hc_attn_base->data), ws.pre[0],
                                  ws.post[0], nt, data.stream) ||
            !launch_hc_sinkhorn(ws.mixes[0], reinterpret_cast<const float *>(hc_attn_scale->data),
                                reinterpret_cast<const float *>(hc_attn_base->data), ws.comb[0], nt,
                                metadata.sinkhorn_eps, data.stream)) return false;
        cudaMemcpyAsync(ws.cur, ws.inp_l[0], nt * kEmbedding * sizeof(float),
                        cudaMemcpyDeviceToDevice, data.stream);
        data.stage = "Q/KV projection";
        const auto * attn_norm = get("attn_norm.weight");
        if (!attn_norm || !launch_rms_norm(ws.cur, reinterpret_cast<const float *>(attn_norm->data),
                                           ws.cur, kEmbedding, nt, metadata.norm_eps, data.stream)) return false;
        const auto * q_a = get("attn_q_a.weight");
        const auto * q_a_norm = get("attn_q_a_norm.weight");
        const auto * q_b = get("attn_q_b.weight");
        if (!q_a || !q_a_norm || !q_b || !launch_gemv(*q_a, ws.cur, ws.qr, nt, data.stream) ||
            !launch_rms_norm(ws.qr, reinterpret_cast<const float *>(q_a_norm->data), ws.qr,
                             1280, nt, metadata.norm_eps, data.stream) ||
            !launch_gemv(*q_b, ws.qr, ws.q, nt, data.stream) ||
            !launch_rope(ws.q, ws.q, static_cast<size_t>(q_b->ne[1]), nt, ws.positions,
                         metadata.raw_rope, data.stream)) return false;
        const auto * kv_weight = get("attn_kv.weight");
        const auto * kv_norm = get("attn_kv_a_norm.weight");
        if (!kv_weight || !kv_norm || !launch_gemv(*kv_weight, ws.cur, ws.kv, nt, data.stream) ||
            !launch_rms_norm(ws.kv, reinterpret_cast<const float *>(kv_norm->data), ws.kv,
                             kHeadDim, nt, metadata.norm_eps, data.stream) ||
            !launch_rope(ws.kv, ws.kv, kHeadDim, nt, ws.positions, metadata.raw_rope, data.stream)) return false;
        data.stage = "raw attention";
        // Raw KV storage is connected in Task 9; Layer 0 uses a local gather buffer.
        if (!launch_write_raw_k(ws.kv, ws.raw_gather, ws.positions, nt, data.stream)) return false;
        // Treat the first 256 rows as a temporary raw cache for this partial test.
        if (!launch_gather_raw_k(ws.raw_gather, ws.positions, ws.raw_gather, ws.raw_mask, nt,
                                 kRawCells, data.stream)) return false;
        const auto * sinks = get("attn_sinks.weight");
        if (!sinks || !launch_flash_attention(ws.q, ws.raw_gather, ws.raw_mask,
                                              reinterpret_cast<const float *>(sinks->data), ws.attention,
                                              static_cast<uint32_t>(q_b->ne[1] / kHeadDim), kRawCells,
                                              nt, data.stream) ||
            !launch_derope(ws.attention, ws.attention, static_cast<size_t>(q_b->ne[1]), nt,
                           ws.positions, metadata.raw_rope, data.stream)) return false;
        data.stage = "attention output projections";
        const auto * output_a = get("attn_output_a.weight");
        const auto * output_b = get("attn_output_b.weight");
        if (!output_a || !output_b) return false;
        for (uint32_t group = 0; group < static_cast<uint32_t>(output_a->ne[2]); ++group) {
            DeviceTensor view = *output_a;
            view.data += static_cast<size_t>(group) * output_a->ne[1] * output_a->row_bytes;
            view.ne[2] = 1;
            for (uint32_t token = 0; token < nt; ++token) {
                if (!launch_gemv(view, ws.attention + token * q_b->ne[1] +
                                         group * static_cast<size_t>(output_a->ne[0]),
                                 ws.output_a + token * output_a->ne[1] * output_a->ne[2] +
                                 group * output_a->ne[1], 1, data.stream)) return false;
            }
        }
        if (!launch_gemv(*output_b, ws.output_a, ws.attention_partial, nt, data.stream) ||
            !data.allreduce->launch(ws.attention_partial, ws.attention_reduced, nt * kEmbedding,
                                    0, data.stream) ||
            !launch_hc_post(ws.attention_reduced, ws.residual, ws.post[0], ws.comb[0],
                            ws.inp_l[1], kEmbedding, nt, data.stream)) return false;

        data.stage = "FFN HC";
        cudaMemcpyAsync(ws.residual, ws.inp_l[1], nt * 4 * kEmbedding * sizeof(float),
                        cudaMemcpyDeviceToDevice, data.stream);
        if (!launch_rms_norm(ws.inp_l[1], ws.ones_hc, ws.flat, 4 * kEmbedding, nt,
                             metadata.norm_eps, data.stream)) return false;
        const auto * hc_ffn = get("hc_ffn_fn.weight");
        const auto * hc_ffn_scale = get("hc_ffn_scale.weight");
        const auto * hc_ffn_base = get("hc_ffn_base.weight");
        if (!hc_ffn || !hc_ffn_scale || !hc_ffn_base ||
            !launch_hc_mixes(ws.flat, *hc_ffn, reinterpret_cast<const float *>(hc_ffn_scale->data),
                             reinterpret_cast<const float *>(hc_ffn_base->data), ws.mixes[1], nt,
                             data.stream) ||
            !launch_hc_activation(ws.mixes[1], reinterpret_cast<const float *>(hc_ffn_scale->data),
                                  reinterpret_cast<const float *>(hc_ffn_base->data), ws.pre[1],
                                  ws.post[1], nt, data.stream) ||
            !launch_hc_sinkhorn(ws.mixes[1], reinterpret_cast<const float *>(hc_ffn_scale->data),
                                reinterpret_cast<const float *>(hc_ffn_base->data), ws.comb[1], nt,
                                metadata.sinkhorn_eps, data.stream) ||
            !launch_hc_pre(ws.inp_l[1], ws.pre[0], ws.cur, kEmbedding, nt, data.stream)) return false;
        const auto * ffn_norm = get("ffn_norm.weight");
        if (!ffn_norm || !launch_rms_norm(ws.cur, reinterpret_cast<const float *>(ffn_norm->data),
                                          ws.cur, kEmbedding, nt, metadata.norm_eps, data.stream)) return false;
        data.stage = "router";
        const auto * router = get("ffn_gate_inp.weight");
        const auto * bias = get("exp_probs_b.bias");
        if (!router || !bias || !launch_gemv(*router, ws.cur, ws.router_logits, nt, data.stream) ||
            !launch_router_top6(ws.router_logits, reinterpret_cast<const float *>(bias->data),
                                ws.router_probs, ws.top_ids, ws.top_weights, nt, data.stream)) return false;
        cudaMemsetAsync(ws.moe_partial, 0, nt * kEmbedding * sizeof(float), data.stream);
        data.host_top_ids.resize(nt * 6);
        data.host_top_weights.resize(nt * 6);
        cudaMemcpyAsync(data.host_top_ids.data(), ws.top_ids, data.host_top_ids.size() * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, data.stream);
        cudaMemcpyAsync(data.host_top_weights.data(), ws.top_weights,
                        data.host_top_weights.size() * sizeof(float), cudaMemcpyDeviceToHost, data.stream);
        cudaStreamSynchronize(data.stream);

        const TensorInfo * gate_info = loader->find_tensor(layer_prefix + "ffn_gate_exps.weight");
        const TensorInfo * up_info = loader->find_tensor(layer_prefix + "ffn_up_exps.weight");
        const TensorInfo * down_info = loader->find_tensor(layer_prefix + "ffn_down_exps.weight");
        if (!gate_info || !up_info || !down_info) return false;
        data.stage = "GPU experts";
        std::vector<uint8_t> seen(384, 0);
        std::vector<float> weights_for_expert(nt);
        for (size_t slot = 0; slot < data.host_top_ids.size(); ++slot) {
            const uint32_t id = static_cast<uint32_t>(data.host_top_ids[slot]);
            const auto & expert = weights->expert(0, id);
            if (seen[id] || expert.location != (rank == 0 ? ExpertLocation::Gpu0 : ExpertLocation::Gpu1)) continue;
            seen[id] = 1;
            auto gate = expert_descriptor(*gate_info, expert, false, rank);
            auto up = expert_descriptor(*up_info, expert, false, rank);
            up.data = expert.device_up;
            auto down = expert_descriptor(*down_info, expert, true, rank);
            if (!launch_gemv(gate, ws.cur, ws.expert_gate, nt, data.stream) ||
                !launch_gemv(up, ws.cur, ws.expert_up, nt, data.stream) ||
                !launch_q2_swiglu(ws.expert_gate, ws.expert_up, ws.expert_activation,
                                  nt * kExpertFfn, data.stream) ||
                !launch_gemv(down, ws.expert_activation, ws.expert_down, nt, data.stream)) return false;
            std::fill(weights_for_expert.begin(), weights_for_expert.end(), 0.0f);
            for (uint32_t token = 0; token < nt; ++token) {
                for (uint32_t k = 0; k < 6; ++k) {
                    if (static_cast<uint32_t>(data.host_top_ids[token * 6 + k]) == id) {
                        weights_for_expert[token] = data.host_top_weights[token * 6 + k];
                    }
                }
            }
            cudaMemcpyAsync(ws.expert_weights, weights_for_expert.data(), nt * sizeof(float),
                            cudaMemcpyHostToDevice, data.stream);
            if (!launch_accumulate_weighted(ws.expert_down, ws.expert_weights, ws.moe_partial,
                                            kEmbedding, nt, data.stream)) return false;
        }

        data.stage = "shared expert";
        const auto * shared_gate = get("ffn_gate_shexp.weight");
        const auto * shared_up = get("ffn_up_shexp.weight");
        const auto * shared_down = get("ffn_down_shexp.weight");
        if (!shared_gate || !shared_up || !shared_down ||
            !launch_gemv(*shared_gate, ws.cur, ws.shared_gate, nt, data.stream) ||
            !launch_gemv(*shared_up, ws.cur, ws.shared_up, nt, data.stream) ||
            !launch_q2_swiglu(ws.shared_gate, ws.shared_up, ws.shared_activation,
                              nt * static_cast<size_t>(shared_gate->ne[1]), data.stream) ||
            !launch_gemv(*shared_down, ws.shared_activation, ws.shared_partial, nt, data.stream)) return false;
        cudaMemsetAsync(ws.ffn_partial, 0, nt * kEmbedding * sizeof(float), data.stream);
        std::vector<float> ones(nt, 1.0f);
        cudaMemcpyAsync(ws.expert_weights, ones.data(), nt * sizeof(float),
                        cudaMemcpyHostToDevice, data.stream);
        if (!launch_accumulate_weighted(ws.moe_partial, ws.expert_weights, ws.ffn_partial,
                                        kEmbedding, nt, data.stream) ||
            !launch_accumulate_weighted(ws.shared_partial, ws.expert_weights, ws.ffn_partial,
                                        kEmbedding, nt, data.stream)) return false;
        data.stage = "CPU MoE";
        if (rank == 0 && options.enable_cpu_moe) {
            cpu_hidden.resize(nt * kEmbedding);
            cudaMemcpyAsync(cpu_hidden.data(), ws.cur, cpu_hidden.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, data.stream);
            cudaStreamSynchronize(data.stream);
            cpu_input_q8.resize(nt * 20);
            for (uint32_t token = 0; token < nt; ++token) {
                cpu::quantize_q8_k(cpu_hidden.data() + token * kEmbedding,
                              cpu_input_q8.data() + token * 20, 20);
            }
            cpu_requests.clear();
            cpu_requests.reserve(nt * 6);
            cpu_mid.clear();
            cpu_mid.reserve(nt * 6 * 9);
            cpu_output.clear();
            cpu_output.reserve(nt * 6 * kEmbedding);
            for (uint32_t token = 0; token < nt; ++token) {
                for (uint32_t k = 0; k < 6; ++k) {
                    const uint32_t id = static_cast<uint32_t>(data.host_top_ids[token * 6 + k]);
                    const auto & expert = weights->expert(0, id);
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
                    request.mid_blocks = 9;
                    request.gate_rows = kExpertFfn;
                    request.down_rows = kEmbedding;
                    request.weight = data.host_top_weights[token * 6 + k];
                    request.timeout = nullptr;
                    cpu_mid.resize(cpu_mid.size() + 9);
                    request.mid = cpu_mid.data() + cpu_mid.size() - 9;
                    cpu_output.resize(cpu_output.size() + kEmbedding, 0.0f);
                    request.output = cpu_output.data() + cpu_output.size() - kEmbedding;
                    cpu_requests.push_back(request);
                }
            }
            for (const auto & request : cpu_requests) cpu_pool.submit(request);
            const uint64_t sequence = ++mailbox_sequence;
            if (!launch_cpu_dispatch(request_sequence, sequence, data.stream) ||
                !launch_cpu_combine(done_sequence, sequence, ws.timeout_flag, 5000000000ULL,
                                    data.stream)) return false;
            const bool cpu_ok = cpu_pool.wait_idle();
            *done_sequence = sequence;
            if (!cpu_ok) {
                set_error("CPU MoE timeout");
                return false;
            }
            cudaMemcpyAsync(ws.cpu_partial, cpu_output.data(), cpu_output.size() * sizeof(float),
                            cudaMemcpyHostToDevice, data.stream);
            if (!launch_accumulate_weighted(ws.cpu_partial, ws.expert_weights, ws.ffn_partial,
                                            kEmbedding, nt, data.stream)) return false;
        }
        data.stage = "FFN AllReduce";
        if (!data.allreduce->launch(ws.ffn_partial, ws.ffn_output, nt * kEmbedding,
                                    1, data.stream) ||
            !launch_hc_post(ws.ffn_output, ws.residual, ws.post[1], ws.comb[1],
                            ws.inp_l[0], kEmbedding, nt, data.stream)) return false;

        data.stage = "output head";
        if (!launch_hc_pre(ws.inp_l[0], ws.pre[1], ws.cur, kEmbedding, nt, data.stream)) return false;
        const auto * output_norm = weights->global_tensor(rank, "output_norm.weight");
        const auto * output = weights->global_tensor(rank, "output.weight");
        if (!output_norm || !output ||
            !launch_rms_norm(ws.cur, reinterpret_cast<const float *>(output_norm->data), ws.cur,
                             kEmbedding, nt, metadata.norm_eps, data.stream) ||
            !launch_gemv(*output, ws.cur, ws.local_logits, nt, data.stream)) return false;
        (void) position;
        return true;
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
        std::vector<int64_t> positions(nt);
        for (uint32_t i = 0; i < nt; ++i) positions[i] = static_cast<int64_t>(position + i);
        const uint32_t step = ++step_sequence;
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
        std::thread worker0([&]() { ok[0] = run_layer0(0, nt, position); });
        std::thread worker1([&]() { ok[1] = run_layer0(1, nt, position); });
        worker0.join();
        worker1.join();
        for (auto & rank : ranks) {
            cudaSetDevice(rank.rank);
            cudaStreamSynchronize(rank.stream);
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
        if (!ok[0] || !ok[1]) {
            if (error.empty()) {
                const uint32_t failed = !ok[0] ? 0 : 1;
                error = "Layer 0 Decode failed on GPU " + std::to_string(failed) +
                        " at " + ranks[failed].stage;
            }
            return false;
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
        result.forward_ms = 0.0;
        error = "40-layer Decode is not implemented yet";
        return false;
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

const std::string & DecodeEngine::error() const {
    static const std::string empty;
    return impl_ != nullptr ? impl_->error : empty;
}

} // namespace ds41
