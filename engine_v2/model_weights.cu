#include "model_weights.hpp"
#include "quant_types.hpp"

#include <cuda_runtime_api.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <thread>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ds41 {
namespace {

constexpr size_t kArenaAlignment = 256;

__global__ void copy_rows_kernel(const uint8_t * source, uint8_t * destination,
                                 size_t source_pitch, size_t destination_pitch,
                                 size_t width, size_t height) {
    const size_t row = blockIdx.x;
    if (row >= height) {
        return;
    }
    const uint8_t * source_row = source + row * source_pitch;
    uint8_t * destination_row = destination + row * destination_pitch;
    for (size_t i = threadIdx.x; i < width; i += blockDim.x) {
        destination_row[i] = source_row[i];
    }
}

__global__ void repack_rows_kernel(const uint8_t * source, uint8_t * destination,
                                   size_t rows, size_t blocks_per_row,
                                   size_t src_pitch, size_t dst_pitch,
                                   size_t src_block_bytes, size_t dst_block_bytes) {
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    const uint8_t * src_row = source + row * src_pitch;
    uint8_t * dst_row = destination + row * dst_pitch;
    for (size_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t * src_block = src_row + b * src_block_bytes;
        uint8_t * dst_block = dst_row + b * dst_block_bytes;
        for (size_t i = 0; i < src_block_bytes; ++i) dst_block[i] = src_block[i];
        for (size_t i = src_block_bytes; i < dst_block_bytes; ++i) dst_block[i] = 0;
    }
}

size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

bool ends_with(const std::string & value, const std::string & suffix) {
    return value.size() >= suffix.size() &&
           std::equal(suffix.rbegin(), suffix.rend(), value.rbegin());
}

// ホットな固定重みは GPU1 の共有コピーに加えて GPU0 のローカル VRAM へ複製する。
// NVLink peer access を経由せずに参照できるようにする 5 種類。
bool is_hot_mirror_tensor(const std::string & name) {
    static const std::array<const char *, 6> suffixes = {
        "ffn_gate_inp.weight", "hc_attn_fn.weight", "hc_ffn_fn.weight",
        "attn_q_a.weight", "attn_kv.weight", "engram_kv.weight"};
    for (const char * suffix : suffixes) {
        if (ends_with(name, suffix)) {
            return true;
        }
    }
    return false;
}

bool is_expert_tensor(const std::string & name) {
    return name.find(".ffn_gate_exps.") != std::string::npos ||
           name.find(".ffn_up_exps.") != std::string::npos ||
           name.find(".ffn_down_exps.") != std::string::npos ||
           name.find(".ffn_gate_up_exps.") != std::string::npos;
}

void advise_range(const uint8_t * data, size_t bytes, int advice) {
    if (data == nullptr || bytes == 0) {
        return;
    }
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        return;
    }
    const uintptr_t start = reinterpret_cast<uintptr_t>(data) &
                            ~(static_cast<uintptr_t>(page_size) - 1);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(data) + bytes +
                           static_cast<uintptr_t>(page_size) - 1) &
                          ~(static_cast<uintptr_t>(page_size) - 1);
    ::madvise(reinterpret_cast<void *>(start), end - start, advice);
}

std::string cuda_error(cudaError_t status) {
    return std::string("CUDA: ") + cudaGetErrorString(status);
}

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

struct FixedPiece {
    const TensorInfo * tensor = nullptr;
    size_t device_offset = 0;
    size_t source_offset = 0;
    size_t bytes = 0;           // padded destination region (arena allocation)
    size_t src_bytes = 0;       // unpadded source copy size (host staging)
    std::array<int64_t, 4> ne = {1, 1, 1, 1};
    size_t row_bytes = 0;       // padded row pitch (device layout)
    bool shared = false;
    bool row_split = false;
    size_t source_byte_offset = 0;
    size_t full_row_bytes = 0;   // unpadded full row pitch (source)
    size_t local_row_bytes = 0;  // unpadded local row pitch (source)
    size_t columns = 0;
};

struct FixedTensorPlan {
    const TensorInfo * tensor = nullptr;
    std::array<std::vector<FixedPiece>, 2> pieces;
};

FixedPiece contiguous_piece(const TensorInfo & tensor, uint32_t rank,
                            size_t source_offset, size_t bytes,
                            const std::array<int64_t, 4> & ne) {
    FixedPiece piece;
    piece.tensor = &tensor;
    piece.source_offset = source_offset;
    piece.src_bytes = bytes;
    piece.ne = ne;
    piece.ne[3] = tensor.ne[3];
    const auto qtype = static_cast<quant::QuantType>(tensor.type);
    piece.row_bytes = quant::padded_row_bytes(qtype, ne[0]);
    size_t rows = 1;
    for (size_t i = 1; i < ne.size(); ++i) rows *= static_cast<size_t>(ne[i]);
    piece.bytes = piece.row_bytes * rows;
    (void) rank;
    return piece;
}

std::vector<FixedPiece> make_fixed_pieces(const TensorInfo & tensor, uint32_t rank) {
    std::vector<FixedPiece> result;
    const std::string & name = tensor.name;
    const bool shared_gate_up = ends_with(name, ".ffn_gate_shexp.weight") ||
                                ends_with(name, ".ffn_up_shexp.weight");
    const bool shared_down = ends_with(name, ".ffn_down_shexp.weight");
    const bool column_split = name == "token_embd.weight" || name == "output.weight" ||
                              ends_with(name, ".attn_q_b.weight") || shared_gate_up;
    const bool row_split = ends_with(name, ".attn_output_b.weight") || shared_down;
    const bool output_a_split = ends_with(name, ".attn_output_a.weight");
    const bool sink_split = ends_with(name, ".attn_sinks.weight");

    if (output_a_split) {
        if (tensor.ne[0] != 4096 || tensor.ne[1] != 8192 || tensor.nbytes % 2 != 0) {
            throw std::runtime_error("invalid attention output-a layout for " + name);
        }
        auto ne = tensor.ne;
        ne[1] = 1024;
        ne[2] = 4;
        const size_t half = tensor.nbytes / 2;
        result.push_back(contiguous_piece(tensor, rank, rank * half, half, ne));
        return result;
    }

    if (column_split) {
        int64_t first = tensor.ne[1] / 2;
        int64_t second = tensor.ne[1] - first;
        if (shared_gate_up) {
            first = 1280;
            second = 1024;
        }
        if (name == "output.weight") {
            first = 80640;
            second = tensor.ne[1] - first;
        }
        if (first <= 0 || second <= 0 || first + second != tensor.ne[1]) {
            throw std::runtime_error("invalid column split for " + name);
        }
        const int64_t local = rank == 0 ? first : second;
        const int64_t start = rank == 0 ? 0 : first;
        auto ne = tensor.ne;
        ne[1] = local;
        const size_t plane = tensor.row_bytes * static_cast<size_t>(tensor.ne[2]) *
                             static_cast<size_t>(tensor.ne[3]);
        result.push_back(contiguous_piece(tensor, rank,
                                          static_cast<size_t>(start) * plane,
                                          static_cast<size_t>(local) * plane, ne));
        return result;
    }

    if (row_split) {
        int64_t first = tensor.ne[0] / 2;
        int64_t second = tensor.ne[0] - first;
        if (shared_down) {
            first = 1280;
            second = 1024;
        }
        if (first <= 0 || second <= 0 || first + second != tensor.ne[0]) {
            throw std::runtime_error("invalid row split for " + name);
        }
        const int64_t local = rank == 0 ? first : second;
        const int64_t start = rank == 0 ? 0 : first;
        FixedPiece piece;
        piece.tensor = &tensor;
        piece.row_split = true;
        piece.source_byte_offset = gguf_row_bytes(tensor.type, start);
        piece.full_row_bytes = tensor.row_bytes;
        piece.local_row_bytes = gguf_row_bytes(tensor.type, local);
        piece.columns = static_cast<size_t>(tensor.ne[1]) *
                        static_cast<size_t>(tensor.ne[2]) *
                        static_cast<size_t>(tensor.ne[3]);
        const auto qtype = static_cast<quant::QuantType>(tensor.type);
        piece.row_bytes = quant::padded_row_bytes(qtype, local);
        piece.bytes = piece.row_bytes * piece.columns;
        piece.src_bytes = piece.local_row_bytes * piece.columns;
        piece.ne = tensor.ne;
        piece.ne[0] = local;
        result.push_back(std::move(piece));
        return result;
    }

    if (sink_split) {
        if (tensor.type != 0 || tensor.ne != std::array<int64_t, 4>{64, 1, 1, 1}) {
            throw std::runtime_error("invalid attention sink layout for " + name);
        }
        const int64_t local = tensor.ne[0] / 2;
        const int64_t start = rank == 0 ? 0 : local;
        auto ne = tensor.ne;
        ne[0] = local;
        const size_t local_row_bytes = gguf_row_bytes(tensor.type, local);
        const size_t source_offset = gguf_row_bytes(tensor.type, start);
        result.push_back(contiguous_piece(tensor, rank, source_offset,
                                          local_row_bytes, ne));
        return result;
    }

    FixedPiece piece = contiguous_piece(tensor, rank, 0, tensor.nbytes, tensor.ne);
    piece.shared = true;
    result.push_back(std::move(piece));
    return result;
}

struct LayerExpertTensors {
    const TensorInfo * gate = nullptr;
    const TensorInfo * up = nullptr;
    const TensorInfo * down = nullptr;
    size_t gate_slab = 0;      // padded device-layout slab (per expert)
    size_t up_slab = 0;
    size_t down_slab = 0;
    size_t gate_slab_src = 0;  // unpadded host-source slab (per expert)
    size_t up_slab_src = 0;
    size_t down_slab_src = 0;
};

} // namespace

ModelWeights::~ModelWeights() {
    release();
}

void ModelWeights::release() {
    if (mirror_arena_ != nullptr) {
        cudaSetDevice(0);
        cudaFree(mirror_arena_);
        mirror_arena_ = nullptr;
    }
    for (uint32_t rank = 0; rank < 2; ++rank) {
        if (expert_arena_[rank] != nullptr) {
            cudaSetDevice(rank);
            cudaFree(expert_arena_[rank]);
            expert_arena_[rank] = nullptr;
        }
        if (fixed_arena_[rank] != nullptr) {
            cudaSetDevice(rank);
            cudaFree(fixed_arena_[rank]);
            fixed_arena_[rank] = nullptr;
        }
    }
    for (auto & layer : experts_) {
        layer.clear();
    }
    fixed_.clear();
    cpu_.clear();
}

bool ModelWeights::check_ram_guard(uint64_t minimum, size_t & available) {
    std::lock_guard<std::mutex> lock(ram_mutex_);
    available = read_mem_available();
    if (stats_.min_mem_available_bytes == 0 || available < stats_.min_mem_available_bytes) {
        stats_.min_mem_available_bytes = available;
    }
    return available >= minimum;
}

bool ModelWeights::load(const GgufLoader & loader, const LoadOptions & options) {
    const auto started = std::chrono::steady_clock::now();
    error_.clear();
    release();
    stats_ = LoadStats{};
    for (auto & layer : experts_) {
        layer.clear();
    }

    const auto fail = [this](const std::string & message) {
        error_ = message;
        release();
        return false;
    };

    size_t available = 0;
    if (!check_ram_guard(options.ram_guard_bytes, available)) {
        return fail("MemAvailable is below the V2 RAM guard");
    }
    // ホット優先配置: 既定で logs/routing_train_mixed.json を使用して、頻度降順で
    // GPU0/GPU1 へラウンドロビン配分する。無効化は hot_placement_enabled=false または
    // 環境変数 V2_HOT_PLACEMENT=0/off/false/no/disabled（その場合は legacy ID 昇順配分）。
    // パス切替は hot_placement_json / V2_HOT_PLACEMENT_PATH。ラウンドロビン無効は
    // V2_HOT_ROUND_ROBIN=0/off/false/no/disabled（その場合は legacy 降順配分）。
    const char * env_toggle = std::getenv("V2_HOT_PLACEMENT");
    bool hot_enabled = options.hot_placement_enabled;
    if (env_toggle != nullptr) {
        const std::string t(env_toggle);
        hot_enabled = !(t == "0" || t == "off" || t == "false" || t == "no" || t == "disabled");
    }
    const char * env_path = std::getenv("V2_HOT_PLACEMENT_PATH");
    std::string hot_path = options.hot_placement_json;
    if (env_path != nullptr && *env_path != '\0') {
        hot_path = env_path;
    }
    const char * env_rr = std::getenv("V2_HOT_ROUND_ROBIN");
    bool round_robin = options.hot_round_robin;
    if (env_rr != nullptr) {
        const std::string t(env_rr);
        round_robin = !(t == "0" || t == "off" || t == "false" || t == "no" || t == "disabled");
    }
    const bool hot_path_explicit = !hot_path.empty();
    if (hot_path.empty() && hot_enabled) {
        hot_path = "logs/routing_train_mixed.json";
    }
    const auto file_exists = [](const std::string & path) {
        std::ifstream stream(path, std::ios::binary);
        return stream.good();
    };

    PlacementPlan placement;
    bool hot_plan_loaded = false;
    if (hot_enabled && !hot_path.empty() && file_exists(hot_path)) {
        try {
            placement = load_hot_routing_json(hot_path);
            hot_plan_loaded = true;
        } catch (const std::exception & routing_error) {
            // ラウティング統計（各レイヤ 384 個の頻度カウント）ではなく静的スナップショット
            // （各レイヤの順位済み ID 列）の場合は従来の配置ローダーで読む。
            try {
                placement = load_placement_json(hot_path);
                hot_plan_loaded = true;
            } catch (const std::exception & legacy_error) {
                return fail(std::string("hot placement JSON (") + hot_path + "): routing counts parse failed: " +
                            routing_error.what() + "; placement snapshot parse failed: " + legacy_error.what());
            }
        }
    } else if (hot_enabled && hot_path_explicit) {
        return fail(std::string("hot placement JSON path missing: ") + hot_path);
    }
    if (!hot_plan_loaded) {
        if (hot_enabled) {
            // 既定ルーティングログが無い場合は従来の静的 snapshot にフォールバックする。
            if (options.placement_json.empty()) {
                return fail("placement JSON path is empty");
            }
            try {
                placement = load_placement_json(options.placement_json);
            } catch (const std::exception & e) {
                return fail(e.what());
            }
        } else {
            // legacy ID 昇順配置（ホット順序なし: GPU0=ID 昇順 0..N-1）。
            PlacementPlan legacy;
            placement = legacy;
        }
    }

    for (uint32_t rank = 0; rank < 2; ++rank) {
        if (cudaSetDevice(rank) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) {
            return fail(cuda_error(cudaGetLastError()) + " while initializing GPU " +
                        std::to_string(rank));
        }
        size_t total = 0;
        if (cudaMemGetInfo(&stats_.free_bytes[rank], &total) != cudaSuccess) {
            return fail(cuda_error(cudaGetLastError()) + " while querying GPU " +
                        std::to_string(rank));
        }
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        return fail(cuda_error(cudaGetLastError()) + " while selecting GPU 0");
    }
    const cudaError_t peer_status = cudaDeviceEnablePeerAccess(1, 0);
    if (peer_status != cudaSuccess && peer_status != cudaErrorPeerAccessAlreadyEnabled) {
        return fail(cuda_error(peer_status) + " while enabling GPU 1 peer access from GPU 0");
    }

    std::vector<FixedTensorPlan> fixed_plans;
    std::array<size_t, 2> fixed_used = {0, 0};
    size_t hot_mirror_bytes = 0;
    size_t hot_mirror_count = 0;
    try {
        for (const auto & tensor : loader.tensors()) {
            if (is_expert_tensor(tensor.name) || tensor.name == "per_layer_token_embd.weight") {
                continue;
            }
            if (is_hot_mirror_tensor(tensor.name)) {
                const auto qtype = static_cast<quant::QuantType>(tensor.type);
                const size_t padded_rows = static_cast<size_t>(tensor.ne[1]) *
                                            static_cast<size_t>(tensor.ne[2]) *
                                            static_cast<size_t>(tensor.ne[3]);
                const size_t padded_size = quant::padded_row_bytes(qtype, tensor.ne[0]) * padded_rows;
                if (hot_mirror_bytes > std::numeric_limits<size_t>::max() - padded_size) {
                    throw std::runtime_error("hot mirror size overflows");
                }
                hot_mirror_bytes += padded_size;
                ++hot_mirror_count;
            }
            FixedTensorPlan plan;
            plan.tensor = &tensor;
            for (uint32_t rank = 0; rank < 2; ++rank) {
                plan.pieces[rank] = make_fixed_pieces(tensor, rank);
            }
            if (plan.pieces[0].size() != plan.pieces[1].size()) {
                throw std::runtime_error("fixed split piece count mismatch for " + tensor.name);
            }
            for (uint32_t rank = 0; rank < 2; ++rank) {
                for (auto & piece : plan.pieces[rank]) {
                    if (piece.shared && rank == 0) {
                        continue;
                    }
                    piece.device_offset = align_up(fixed_used[rank], kArenaAlignment);
                    fixed_used[rank] = piece.device_offset + piece.bytes;
                }
            }
            for (size_t i = 0; i < plan.pieces[0].size(); ++i) {
                if (plan.pieces[0][i].shared) {
                    plan.pieces[0][i].device_offset = plan.pieces[1][i].device_offset;
                }
            }
            fixed_plans.push_back(std::move(plan));
        }
        // 5 種類 × 40 層 + エングラム重みが全部そろっていることを確認する。
        if (hot_mirror_count < 5 * kLayerCount) {
            throw std::runtime_error("hot mirror tensor count mismatch");
        }
    } catch (const std::exception & e) {
        return fail(e.what());
    }

    for (uint32_t rank = 0; rank < 2; ++rank) {
        stats_.fixed_bytes[rank] = fixed_used[rank];
        const size_t reserve = options.kv_bytes + options.workspace_bytes + options.safety_bytes;
        if (stats_.free_bytes[rank] < reserve ||
            stats_.fixed_bytes[rank] > stats_.free_bytes[rank] - reserve) {
            return fail("fixed weights do not fit with the required GPU reserve");
        }
        if (cudaSetDevice(rank) != cudaSuccess ||
            cudaMalloc(&fixed_arena_[rank], stats_.fixed_bytes[rank]) != cudaSuccess) {
            return fail(cuda_error(cudaGetLastError()) + " while allocating fixed weights");
        }
    }
    if (std::getenv("V2_VERBOSE") != nullptr) {
        std::fprintf(stderr, "[v2] 固定重み領域 GPU0=%.2f GiB GPU1=%.2f GiB\n",
                     stats_.fixed_bytes[0] / 1073741824.0,
                     stats_.fixed_bytes[1] / 1073741824.0);
    }

    const auto fixed_staging_started = std::chrono::steady_clock::now();
    size_t fixed_staging_bytes = 0;
    std::map<const TensorInfo *, size_t> fixed_staging_offsets;
    for (const auto & plan : fixed_plans) {
        if (plan.tensor->nbytes >
            std::numeric_limits<size_t>::max() - fixed_staging_bytes) {
            return fail("fixed staging size overflows");
        }
        fixed_staging_offsets[plan.tensor] = fixed_staging_bytes;
        fixed_staging_bytes += plan.tensor->nbytes;
    }
    if (!check_ram_guard(options.ram_guard_bytes, available)) {
        return fail("MemAvailable is below the V2 RAM guard before fixed staging");
    }
    if (fixed_staging_bytes > available - options.ram_guard_bytes) {
        return fail("MemAvailable cannot cover fixed staging and the V2 RAM guard");
    }
    std::unique_ptr<uint8_t[]> fixed_staging;
    try {
        fixed_staging.reset(new uint8_t[fixed_staging_bytes]);
    } catch (const std::bad_alloc &) {
        return fail("fixed weight staging allocation failed");
    }
    constexpr size_t fixed_io_threads = 24;
    std::vector<std::thread> staging_workers;
    staging_workers.reserve(fixed_io_threads);
    for (size_t worker = 0; worker < fixed_io_threads; ++worker) {
        const size_t begin = fixed_plans.size() * worker / fixed_io_threads;
        const size_t end = fixed_plans.size() * (worker + 1) / fixed_io_threads;
        staging_workers.emplace_back([&, begin, end]() {
            for (size_t i = begin; i < end; ++i) {
                const auto & plan = fixed_plans[i];
                advise_range(plan.tensor->data, plan.tensor->nbytes, MADV_WILLNEED);
                std::memcpy(fixed_staging.get() + fixed_staging_offsets.at(plan.tensor),
                            plan.tensor->data, plan.tensor->nbytes);
            }
        });
    }
    for (auto & worker : staging_workers) {
        worker.join();
    }
    const auto fixed_staging_finished = std::chrono::steady_clock::now();
    if (std::getenv("V2_VERBOSE") != nullptr) {
        std::fprintf(stderr, "[v2] 固定重みステージング %.3f s (%.2f GiB)\n",
                     std::chrono::duration<double>(fixed_staging_finished -
                                                   fixed_staging_started).count(),
                     fixed_staging_bytes / 1073741824.0);
    }
    if (!check_ram_guard(options.ram_guard_bytes, available)) {
        return fail("MemAvailable fell below the V2 RAM guard during fixed staging");
    }

    const auto fixed_copy_started = std::chrono::steady_clock::now();
    std::array<std::string, 2> fixed_errors;
    std::array<bool, 2> fixed_ok = {true, true};
    std::mutex fixed_mutex;
    const auto copy_fixed_for_rank = [&](uint32_t rank) {
        const auto rank_fail = [&](std::string message) {
            fixed_errors[rank] = std::move(message);
            fixed_ok[rank] = false;
        };
        if (cudaSetDevice(rank) != cudaSuccess) {
            rank_fail(cuda_error(cudaGetLastError()));
            return;
        }
        for (const auto & plan : fixed_plans) {
            const uint8_t * staged_tensor = fixed_staging.get() +
                fixed_staging_offsets.at(plan.tensor);
            for (size_t piece_index = 0; piece_index < plan.pieces[rank].size(); ++piece_index) {
                const auto & piece = plan.pieces[rank][piece_index];
                const uint32_t owner_rank = piece.shared ? 1 : rank;
                uint8_t * destination = static_cast<uint8_t *>(fixed_arena_[owner_rank]) +
                                        piece.device_offset;
                if (piece.device_offset > stats_.fixed_bytes[owner_rank] ||
                    piece.bytes > stats_.fixed_bytes[owner_rank] - piece.device_offset) {
                    rank_fail("fixed arena range error for " + piece.tensor->name);
                    return;
                }
                if (piece.shared && rank == 0) {
                    DeviceTensor descriptor;
                    descriptor.source = piece.tensor;
                    descriptor.data = destination;
                    descriptor.ne = piece.ne;
                    descriptor.row_bytes = piece.row_bytes;
                    descriptor.nbytes = piece.bytes;
                    descriptor.rank = owner_rank;
                    std::lock_guard<std::mutex> lock(fixed_mutex);
                    fixed_[piece.tensor->name][rank] = descriptor;
                    continue;
                }
                if (!piece.row_split) {
                    const uint8_t * source = staged_tensor + piece.source_offset;
                    const auto qtype = static_cast<quant::QuantType>(piece.tensor->type);
                    const auto traits_ = quant::traits(qtype);
                    const size_t rows = static_cast<size_t>(piece.ne[1]) * piece.ne[2] * piece.ne[3];
                    const size_t src_pitch = piece.src_bytes / rows;
                    if (traits_.block_size <= 1) {
                        // ブロックが F32/F16/BF16 の要素サイズしかない種類は
                        // パディングが一切入らないので素朴コピーで十分。
                        // ホストステージングは GPU カーネルからは直接読めないので
                        // cudaMemcpyHostToDevice で転送する。
                        if (cudaMemcpy(destination, source, piece.src_bytes,
                                       cudaMemcpyHostToDevice) != cudaSuccess) {
                            rank_fail(cuda_error(cudaGetLastError()) + " while copying " +
                                      piece.tensor->name);
                            return;
                        }
                    } else {
                        const size_t blocks_per_row = static_cast<size_t>(piece.ne[0]) / traits_.block_size;
                        const size_t src_block = traits_.block_bytes;
                        const size_t dst_block = quant::padded_block_bytes(qtype);
                        void * scratch = nullptr;
                        if (cudaMalloc(&scratch, piece.src_bytes) != cudaSuccess) {
                            rank_fail(cuda_error(cudaGetLastError()) +
                                      " while allocating copy scratch");
                            return;
                        }
                        if (cudaMemcpy(scratch, source, piece.src_bytes,
                                       cudaMemcpyHostToDevice) != cudaSuccess) {
                            cudaFree(scratch);
                            rank_fail(cuda_error(cudaGetLastError()) + " while copying " +
                                      piece.tensor->name);
                            return;
                        }
                        repack_rows_kernel<<<static_cast<unsigned int>(rows), 256>>>(
                            static_cast<const uint8_t *>(scratch), destination, rows, blocks_per_row,
                            src_pitch, piece.row_bytes, src_block, dst_block);
                        if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                            cudaFree(scratch);
                            rank_fail(cuda_error(cudaGetLastError()) + " while repacking " +
                                      piece.tensor->name);
                            return;
                        }
                        cudaFree(scratch);
                    }
                } else {
                    // row_split: 元の行は full_row_bytes 間隔で存在するため、
                    // まずローカル幅へ素朴コピーした scratch を作り、その上で再パッキングする。
                    const auto qtype = static_cast<quant::QuantType>(piece.tensor->type);
                    const auto traits_ = quant::traits(qtype);
                    const size_t rows = piece.columns;
                    const size_t blocks_per_row = static_cast<size_t>(piece.ne[0]) / traits_.block_size;
                    const size_t src_block = traits_.block_bytes;
                    const size_t dst_block = quant::padded_block_bytes(qtype);
                    void * temporary = nullptr;
                    void * scratch = nullptr;
                    if (cudaMalloc(&temporary, piece.tensor->nbytes) != cudaSuccess ||
                        cudaMalloc(&scratch, piece.src_bytes) != cudaSuccess) {
                        cudaFree(temporary);
                        cudaFree(scratch);
                        rank_fail(cuda_error(cudaGetLastError()) +
                                  " while allocating row-split staging");
                        return;
                    }
                    if (cudaMemcpy(temporary, staged_tensor, piece.tensor->nbytes,
                                   cudaMemcpyHostToDevice) != cudaSuccess) {
                        cudaFree(temporary);
                        cudaFree(scratch);
                        rank_fail(cuda_error(cudaGetLastError()) + " while copying " +
                                  piece.tensor->name);
                        return;
                    }
                    const uint8_t * device_source = static_cast<uint8_t *>(temporary) +
                        piece.source_byte_offset;
                    copy_rows_kernel<<<static_cast<unsigned int>(rows), 256>>>(
                        device_source, static_cast<uint8_t *>(scratch),
                        piece.full_row_bytes, piece.local_row_bytes,
                        piece.local_row_bytes, rows);
                    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                        cudaFree(temporary);
                        cudaFree(scratch);
                        rank_fail(cuda_error(cudaGetLastError()) + " while slicing " +
                                  piece.tensor->name);
                        return;
                    }
                    repack_rows_kernel<<<static_cast<unsigned int>(rows), 256>>>(
                        static_cast<const uint8_t *>(scratch), destination, rows, blocks_per_row,
                        piece.local_row_bytes, piece.row_bytes, src_block, dst_block);
                    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                        cudaFree(temporary);
                        cudaFree(scratch);
                        rank_fail(cuda_error(cudaGetLastError()) + " while repacking " +
                                  piece.tensor->name);
                        return;
                    }
                    cudaFree(temporary);
                    cudaFree(scratch);
                }
                DeviceTensor descriptor;
                descriptor.source = piece.tensor;
                descriptor.data = destination;
                descriptor.ne = piece.ne;
                descriptor.row_bytes = piece.row_bytes;
                descriptor.nbytes = piece.bytes;
                descriptor.rank = owner_rank;
                std::lock_guard<std::mutex> lock(fixed_mutex);
                fixed_[piece.tensor->name][rank] = descriptor;
            }
        }
    };
    std::thread fixed_gpu0(copy_fixed_for_rank, 0);
    std::thread fixed_gpu1(copy_fixed_for_rank, 1);
    fixed_gpu0.join();
    fixed_gpu1.join();
    const auto fixed_copy_finished = std::chrono::steady_clock::now();
    if (std::getenv("V2_VERBOSE") != nullptr) {
        std::fprintf(stderr, "[v2] 固定重み GPU 転送 %.3f s\n",
                     std::chrono::duration<double>(fixed_copy_finished -
                                                   fixed_copy_started).count());
    }
    for (uint32_t rank = 0; rank < 2; ++rank) {
        if (!fixed_ok[rank]) {
            return fail(fixed_errors[rank]);
        }
    }
    // ホット固定重みのステージングは GPU0 ローカル複製にも使うため、ここでは解放しない。
    if (!check_ram_guard(options.ram_guard_bytes, available)) {
        return fail("MemAvailable fell below the V2 RAM guard during fixed weight copy");
    }

    const auto fixed_finished = std::chrono::steady_clock::now();
    stats_.fixed_seconds = std::chrono::duration<double>(fixed_finished - started).count();
    if (std::getenv("V2_VERBOSE") != nullptr) {
        std::fprintf(stderr, "[v2] fixed weights %.3f s\n", stats_.fixed_seconds);
    }

    if (const auto * engram = loader.find_tensor("per_layer_token_embd.weight")) {
        cpu_["per_layer_token_embd.weight"] = engram;
        if (options.apply_huge_pages) {
            advise_range(engram->data, engram->nbytes, MADV_HUGEPAGE);
        }
    } else {
        return fail("Engram tensor is missing");
    }

    std::array<LayerExpertTensors, kLayerCount> layer_experts;
    size_t expert_bytes_per_rank = 0;
    try {
        for (uint32_t layer = 0; layer < kLayerCount; ++layer) {
            const std::string prefix = "blk." + std::to_string(layer) + ".";
            auto & tensors = layer_experts[layer];
            tensors.gate = loader.find_tensor(prefix + "ffn_gate_exps.weight");
            tensors.up = loader.find_tensor(prefix + "ffn_up_exps.weight");
            tensors.down = loader.find_tensor(prefix + "ffn_down_exps.weight");
            if (!tensors.gate || !tensors.up || !tensors.down) {
                throw std::runtime_error("expert tensors missing in layer " +
                                         std::to_string(layer));
            }
            for (const auto * tensor : {tensors.gate, tensors.up, tensors.down}) {
                const bool gate_or_up = tensor == tensors.gate || tensor == tensors.up;
                const std::array<int64_t, 4> expected = gate_or_up
                    ? std::array<int64_t, 4>{5120, 2304, kExpertCount, 1}
                    : std::array<int64_t, 4>{2304, 5120, kExpertCount, 1};
                if (tensor->ne != expected) {
                    throw std::runtime_error("expert tensor layout mismatch in " + tensor->name);
                }
            }
            const auto pad_row = [&](const TensorInfo * tensor) -> size_t {
                const auto qtype = static_cast<quant::QuantType>(tensor->type);
                return quant::padded_row_bytes(qtype, tensor->ne[0]);
            };
            const size_t gate_rows = static_cast<size_t>(tensors.gate->ne[1]);
            const size_t up_rows = static_cast<size_t>(tensors.up->ne[1]);
            const size_t down_rows = static_cast<size_t>(tensors.down->ne[1]);
            tensors.gate_slab = pad_row(tensors.gate) * gate_rows;
            tensors.up_slab = pad_row(tensors.up) * up_rows;
            tensors.down_slab = pad_row(tensors.down) * down_rows;
            tensors.gate_slab_src = tensors.gate->row_bytes * gate_rows;
            tensors.up_slab_src = tensors.up->row_bytes * up_rows;
            tensors.down_slab_src = tensors.down->row_bytes * down_rows;
            expert_bytes_per_rank += tensors.gate_slab + tensors.up_slab + tensors.down_slab;
        }
    } catch (const std::exception & e) {
        return fail(e.what());
    }

    for (uint32_t layer = 0; layer < kLayerCount; ++layer) {
        experts_[layer].resize(kExpertCount);
        const auto & tensors = layer_experts[layer];
        for (uint32_t id = 0; id < kExpertCount; ++id) {
            auto & expert = experts_[layer][id];
            expert.host_gate = tensors.gate->data + id * tensors.gate_slab_src;
            expert.host_up = tensors.up->data + id * tensors.up_slab_src;
            expert.host_down = tensors.down->data + id * tensors.down_slab_src;
        }
    }

    for (uint32_t rank = 0; rank < 2; ++rank) {
        size_t total = 0;
        if (cudaSetDevice(rank) != cudaSuccess ||
            cudaMemGetInfo(&stats_.free_bytes[rank], &total) != cudaSuccess) {
            return fail(cuda_error(cudaGetLastError()) + " while querying post-fixed free memory");
        }
    }
    CapacityInput capacity_input;
    capacity_input.free_bytes = stats_.free_bytes;
    capacity_input.fixed_bytes = {0, 0};
    // ここでの free_bytes は固定重み確保後・ミラー確保前。GPU0 のローカル複製分を
    // ここで予約し、エキスパート常駐数を再計算する。
    capacity_input.mirror_bytes = {hot_mirror_bytes, 0};
    const size_t reserve = options.kv_bytes + options.workspace_bytes + options.safety_bytes;
    capacity_input.reserve_bytes = {reserve, reserve};
    capacity_input.expert_bytes = expert_bytes_per_rank;
    const auto capacity = compute_capacities(capacity_input);
    stats_.resident_counts = capacity.counts;
    try {
        if (hot_plan_loaded && round_robin) {
        assign_placement_round_robin(placement, stats_.resident_counts[0], stats_.resident_counts[1]);
    } else {
        assign_placement(placement, stats_.resident_counts[0], stats_.resident_counts[1]);
    }
    } catch (const std::exception & e) {
        return fail(e.what());
    }

    // GPU0 ローカルのホット固定重み複製。GPU1 側の共有コピーはそのまま残し、
    // fixed_tensor(layer, 0, ...) がこのローカル複製を返すように差し替える。
    if (cudaSetDevice(0) != cudaSuccess ||
        cudaMalloc(&mirror_arena_, hot_mirror_bytes) != cudaSuccess) {
        return fail(cuda_error(cudaGetLastError()) + " while allocating hot mirror arena");
    }
    {
        uint8_t * mirror_base = static_cast<uint8_t *>(mirror_arena_);
        size_t offset = 0;
        for (const auto & plan : fixed_plans) {
            if (!is_hot_mirror_tensor(plan.tensor->name)) {
                continue;
            }
            const uint8_t * source = fixed_staging.get() + fixed_staging_offsets.at(plan.tensor);
            const auto qtype = static_cast<quant::QuantType>(plan.tensor->type);
            const auto traits_ = quant::traits(qtype);
            const size_t rows = static_cast<size_t>(plan.tensor->ne[1]) *
                                static_cast<size_t>(plan.tensor->ne[2]) *
                                static_cast<size_t>(plan.tensor->ne[3]);
            const size_t blocks_per_row = static_cast<size_t>(plan.tensor->ne[0]) / traits_.block_size;
            const size_t src_pitch = plan.tensor->row_bytes;
            const size_t dst_pitch = quant::padded_row_bytes(qtype, plan.tensor->ne[0]);
            const size_t dst_bytes = dst_pitch * rows;
            void * scratch = nullptr;
            if (cudaMalloc(&scratch, plan.tensor->nbytes) != cudaSuccess) {
                return fail(cuda_error(cudaGetLastError()) + " while allocating mirror scratch");
            }
            if (cudaMemcpy(scratch, source, plan.tensor->nbytes,
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(scratch);
                return fail(cuda_error(cudaGetLastError()) + " while copying " + plan.tensor->name);
            }
            repack_rows_kernel<<<static_cast<unsigned int>(rows), 256>>>(
                static_cast<const uint8_t *>(scratch), mirror_base + offset, rows, blocks_per_row,
                src_pitch, dst_pitch, traits_.block_bytes, quant::padded_block_bytes(qtype));
            if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                cudaFree(scratch);
                return fail(cuda_error(cudaGetLastError()) + " while repacking mirror " +
                           plan.tensor->name);
            }
            cudaFree(scratch);
            DeviceTensor descriptor;
            descriptor.source = plan.tensor;
            descriptor.data = mirror_base + offset;
            descriptor.ne = plan.tensor->ne;
            descriptor.row_bytes = dst_pitch;
            descriptor.nbytes = dst_bytes;
            descriptor.rank = 0;
            std::lock_guard<std::mutex> lock(fixed_mutex);
            fixed_[plan.tensor->name][0] = descriptor;
            offset += dst_bytes;
        }
        if (offset != hot_mirror_bytes) {
            return fail("hot mirror arena layout mismatch");
        }
    }
    stats_.mirror_bytes[0] = hot_mirror_bytes;
    fixed_staging.reset();
    for (const auto & plan : fixed_plans) {
        advise_range(plan.tensor->data, plan.tensor->nbytes, POSIX_MADV_DONTNEED);
    }
    if (!check_ram_guard(options.ram_guard_bytes, available)) {
        return fail("MemAvailable fell below the V2 RAM guard after mirror copy");
    }
    if (std::getenv("V2_VERBOSE") != nullptr) {
        std::fprintf(stderr, "[v2] ホット固定重み GPU0 ローカル複製 %.2f MiB\n",
                     hot_mirror_bytes / 1048576.0);
    }

    for (uint32_t rank = 0; rank < 2; ++rank) {
        if (stats_.resident_counts[rank] > 0 &&
            expert_bytes_per_rank > std::numeric_limits<size_t>::max() /
                                       stats_.resident_counts[rank]) {
            return fail("expert arena size overflows");
        }
        stats_.expert_bytes[rank] = expert_bytes_per_rank * stats_.resident_counts[rank];
        if (stats_.expert_bytes[rank] > 0) {
            if (cudaSetDevice(rank) != cudaSuccess ||
                cudaMalloc(&expert_arena_[rank], stats_.expert_bytes[rank]) != cudaSuccess) {
                return fail(cuda_error(cudaGetLastError()) +
                            " while allocating expert arena on GPU " + std::to_string(rank));
            }
        }
    }

    std::array<size_t, 2> max_staging_bytes = {0, 0};
    for (uint32_t rank = 0; rank < 2; ++rank) {
        for (uint32_t layer = 0; layer < kLayerCount; ++layer) {
            const auto & tensors = layer_experts[layer];
            const size_t count = rank == 0 ? placement.gpu0[layer].size()
                                           : placement.gpu1[layer].size();
            for (size_t slab : {tensors.gate_slab_src, tensors.up_slab_src, tensors.down_slab_src}) {
                if (count > std::numeric_limits<size_t>::max() / slab) {
                    return fail("expert staging size overflows");
                }
                max_staging_bytes[rank] = std::max(max_staging_bytes[rank], count * slab);
            }
        }
    }
    if (max_staging_bytes[1] >
        std::numeric_limits<size_t>::max() - max_staging_bytes[0]) {
        return fail("combined expert staging size overflows");
    }
    const size_t combined_staging_bytes = max_staging_bytes[0] + max_staging_bytes[1];
    if (!check_ram_guard(options.ram_guard_bytes, available)) {
        return fail("MemAvailable is below the V2 RAM guard before expert staging");
    }
    if (combined_staging_bytes > available - options.ram_guard_bytes) {
        return fail("MemAvailable cannot cover expert staging and the V2 RAM guard");
    }

    if (std::getenv("V2_VERBOSE") != nullptr) {
        std::fprintf(stderr,
                     "[v2] エキスパート常駐数 GPU0=%u GPU1=%u, 転送量 %.2f / %.2f GiB\n",
                     stats_.resident_counts[0], stats_.resident_counts[1],
                     stats_.expert_bytes[0] / 1073741824.0,
                     stats_.expert_bytes[1] / 1073741824.0);
    }
    const auto expert_started = std::chrono::steady_clock::now();
    std::array<std::string, 2> rank_errors;
    std::array<bool, 2> rank_ok = {true, true};
    const auto copy_experts_for_rank = [&](uint32_t rank) {
        const auto rank_fail = [&](std::string message) {
            rank_errors[rank] = std::move(message);
            rank_ok[rank] = false;
        };
        size_t rank_available = 0;
        if (cudaSetDevice(rank) != cudaSuccess) {
            rank_fail(cuda_error(cudaGetLastError()));
            return;
        }
        std::unique_ptr<uint8_t[]> staging;
        if (max_staging_bytes[rank] > 0) {
            try {
                staging.reset(new uint8_t[max_staging_bytes[rank]]);
            } catch (const std::bad_alloc &) {
                rank_fail("expert staging allocation failed");
                return;
            }
            if (!check_ram_guard(options.ram_guard_bytes, rank_available)) {
                rank_fail("MemAvailable fell below the V2 RAM guard during staging allocation");
                return;
            }
        }

        size_t offset = 0;
        for (uint32_t layer = 0; layer < kLayerCount; ++layer) {
            if (!check_ram_guard(options.ram_guard_bytes, rank_available)) {
                rank_fail("MemAvailable fell below the V2 RAM guard during expert copy");
                return;
            }
            const auto & tensors = layer_experts[layer];
            const auto & ids = rank == 0 ? placement.gpu0[layer] : placement.gpu1[layer];
            if (ids.empty()) {
                continue;
            }
            uint8_t * gate_base = static_cast<uint8_t *>(expert_arena_[rank]) + offset;
            offset += ids.size() * tensors.gate_slab;
            uint8_t * up_base = static_cast<uint8_t *>(expert_arena_[rank]) + offset;
            offset += ids.size() * tensors.up_slab;
            uint8_t * down_base = static_cast<uint8_t *>(expert_arena_[rank]) + offset;
            offset += ids.size() * tensors.down_slab;

            const auto copy_tensor = [&](const TensorInfo * tensor, size_t slab_src,
                                         size_t slab_padded, uint8_t * device_base,
                                         const uint8_t * ExpertRef::*host_member,
                                         uint8_t * ExpertRef::*device_member) -> bool {
                constexpr size_t io_threads = 24;
                std::vector<std::thread> workers;
                workers.reserve(io_threads);
                for (size_t worker = 0; worker < io_threads; ++worker) {
                    const size_t begin = ids.size() * worker / io_threads;
                    const size_t end = ids.size() * (worker + 1) / io_threads;
                    workers.emplace_back([&, begin, end]() {
                        for (size_t slot = begin; slot < end; ++slot) {
                            const auto & expert = experts_[layer][ids[slot]];
                            const uint8_t * source = expert.*host_member;
                            advise_range(source, slab_src, MADV_WILLNEED);
                            std::memcpy(staging.get() + slot * slab_src, source, slab_src);
                        }
                    });
                }
                for (auto & worker : workers) {
                    worker.join();
                }
                const auto qtype = static_cast<quant::QuantType>(tensor->type);
                const auto traits_ = quant::traits(qtype);
                const size_t rows = static_cast<size_t>(ids.size()) *
                                    static_cast<size_t>(tensor->ne[1]);
                const size_t blocks_per_row = static_cast<size_t>(tensor->ne[0]) / traits_.block_size;
                const size_t src_pitch = tensor->row_bytes;
                const size_t dst_pitch = quant::padded_row_bytes(qtype, tensor->ne[0]);
                void * scratch = nullptr;
                if (cudaMalloc(&scratch, ids.size() * slab_src) != cudaSuccess) {
                    rank_fail(cuda_error(cudaGetLastError()) +
                              " while allocating expert scratch");
                    return false;
                }
                if (cudaMemcpy(scratch, staging.get(), ids.size() * slab_src,
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaFree(scratch);
                    rank_fail(cuda_error(cudaGetLastError()) + " while copying " + tensor->name);
                    return false;
                }
                repack_rows_kernel<<<static_cast<unsigned int>(rows), 256>>>(
                    static_cast<const uint8_t *>(scratch), device_base, rows, blocks_per_row,
                    src_pitch, dst_pitch, traits_.block_bytes,
                    quant::padded_block_bytes(qtype));
                if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                    cudaFree(scratch);
                    rank_fail(cuda_error(cudaGetLastError()) + " while repacking " +
                              tensor->name);
                    return false;
                }
                cudaFree(scratch);
                for (size_t slot = 0; slot < ids.size(); ++slot) {
                    auto & expert = experts_[layer][ids[slot]];
                    expert.*device_member = device_base + slot * slab_padded;
                }
                return true;
            };

            if (!copy_tensor(tensors.gate, tensors.gate_slab_src, tensors.gate_slab, gate_base,
                             &ExpertRef::host_gate, &ExpertRef::device_gate) ||
                !copy_tensor(tensors.up, tensors.up_slab_src, tensors.up_slab, up_base,
                             &ExpertRef::host_up, &ExpertRef::device_up) ||
                !copy_tensor(tensors.down, tensors.down_slab_src, tensors.down_slab, down_base,
                             &ExpertRef::host_down, &ExpertRef::device_down)) {
                return;
            }
            for (size_t slot = 0; slot < ids.size(); ++slot) {
                auto & expert = experts_[layer][ids[slot]];
                expert.location = rank == 0 ? ExpertLocation::Gpu0 : ExpertLocation::Gpu1;
                expert.slot = static_cast<uint32_t>(slot);
            }
            if (std::getenv("V2_VERBOSE") != nullptr && (layer + 1) % 10 == 0) {
                const auto now = std::chrono::steady_clock::now();
                std::fprintf(stderr, "[v2] GPU%u experts layer %u/40, %.3f s\n",
                             rank, layer + 1,
                             std::chrono::duration<double>(now - expert_started).count());
            }
        }
        if (offset != stats_.expert_bytes[rank]) {
            rank_fail("expert arena layout mismatch");
        }
    };
    std::thread gpu0_worker(copy_experts_for_rank, 0);
    std::thread gpu1_worker(copy_experts_for_rank, 1);
    gpu0_worker.join();
    gpu1_worker.join();
    for (uint32_t rank = 0; rank < 2; ++rank) {
        if (!rank_ok[rank]) {
            return fail(rank_errors[rank]);
        }
    }
    for (const auto & tensors : layer_experts) {
        advise_range(tensors.gate->data, tensors.gate->nbytes, POSIX_MADV_DONTNEED);
        advise_range(tensors.up->data, tensors.up->nbytes, POSIX_MADV_DONTNEED);
        advise_range(tensors.down->data, tensors.down->nbytes, POSIX_MADV_DONTNEED);
    }
    const auto expert_finished = std::chrono::steady_clock::now();
    stats_.expert_seconds = std::chrono::duration<double>(expert_finished - expert_started).count();
    if (std::getenv("V2_VERBOSE") != nullptr) {
        std::fprintf(stderr, "[v2] expert weights %.3f s\n", stats_.expert_seconds);
    }

    uint64_t missing = 0;
    for (const auto & layer : experts_) {
        for (const auto & expert : layer) {
            if (!expert.host_gate || !expert.host_up || !expert.host_down) {
                ++missing;
            }
            if (expert.location != ExpertLocation::Cpu &&
                (!expert.device_gate || !expert.device_up || !expert.device_down)) {
                ++missing;
            }
        }
    }
    stats_.missing_expert_refs = missing;
    if (missing != 0) {
        return fail("expert pointer resolution failed");
    }

    for (uint32_t rank = 0; rank < 2; ++rank) {
        size_t total = 0;
        if (cudaSetDevice(rank) != cudaSuccess ||
            cudaMemGetInfo(&stats_.free_bytes[rank], &total) != cudaSuccess) {
            return fail(cuda_error(cudaGetLastError()) + " while querying final free memory");
        }
        if (stats_.free_bytes[rank] < reserve) {
            return fail("final GPU free memory is below the required reserve");
        }
    }
    if (!check_ram_guard(options.ram_guard_bytes, stats_.mem_available_bytes)) {
        return fail("MemAvailable is below the V2 RAM guard after load");
    }
    const auto finished = std::chrono::steady_clock::now();
    stats_.load_seconds = std::chrono::duration<double>(finished - started).count();
    return true;
}

const ExpertRef & ModelWeights::expert(uint32_t layer, uint32_t id) const {
    if (layer >= experts_.size() || id >= experts_[layer].size()) {
        throw std::out_of_range("expert index is out of range");
    }
    return experts_[layer][id];
}

const DeviceTensor * ModelWeights::fixed_tensor(uint32_t layer, uint32_t rank,
                                                const std::string & name) const {
    if (rank >= 2) {
        return nullptr;
    }
    const std::string key = layer == kGlobalLayer
                                ? name
                                : "blk." + std::to_string(layer) + "." + name;
    const auto it = fixed_.find(key);
    if (it == fixed_.end() || it->second[rank].data == nullptr) {
        return nullptr;
    }
    return &it->second[rank];
}

const DeviceTensor * ModelWeights::global_tensor(uint32_t rank, const std::string & name) const {
    return fixed_tensor(kGlobalLayer, rank, name);
}

const TensorInfo * ModelWeights::cpu_tensor(const std::string & name) const {
    const auto it = cpu_.find(name);
    return it == cpu_.end() ? nullptr : it->second;
}

std::array<size_t, 2> ModelWeights::free_bytes() const {
    return stats_.free_bytes;
}

} // namespace ds41
