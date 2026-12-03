#include "cpu_topology.hpp"
#include "gguf_loader.hpp"
#include "model_weights.hpp"
#include "placement.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ds41::TensorInfo;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void append_u32(std::vector<uint8_t> & out, uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>(value >> (8 * i)));
    }
}

void append_u64(std::vector<uint8_t> & out, uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>(value >> (8 * i)));
    }
}

void append_string(std::vector<uint8_t> & out, const std::string & value) {
    append_u64(out, value.size());
    out.insert(out.end(), value.begin(), value.end());
}

void append_kv_u32(std::vector<uint8_t> & out, const std::string & key, uint32_t value) {
    append_string(out, key);
    append_u32(out, 4);
    append_u32(out, value);
}

void append_kv_string(std::vector<uint8_t> & out, const std::string & key, const std::string & value) {
    append_string(out, key);
    append_u32(out, 8);
    append_string(out, value);
}

void append_kv_array(std::vector<uint8_t> & out, const std::string & key,
                     const std::vector<uint32_t> & values) {
    append_string(out, key);
    append_u32(out, 9);
    append_u32(out, 4);
    append_u64(out, values.size());
    for (uint32_t value : values) {
        append_u32(out, value);
    }
}

void append_tensor(std::vector<uint8_t> & out, const std::string & name,
                   const std::vector<uint64_t> & dims, uint32_t type, uint64_t offset) {
    append_string(out, name);
    append_u32(out, static_cast<uint32_t>(dims.size()));
    for (uint64_t dim : dims) {
        append_u64(out, dim);
    }
    append_u32(out, type);
    append_u64(out, offset);
}

size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::vector<uint8_t> make_gguf(uint32_t tensor_type = 14, uint32_t version = 3,
                               const std::string & magic = "GGUF") {
    std::vector<uint8_t> out;
    out.insert(out.end(), magic.begin(), magic.end());
    append_u32(out, version);
    append_u64(out, 2);
    append_u64(out, 3);
    append_kv_u32(out, "general.alignment", 32);
    append_kv_string(out, "test.string", "hello");
    append_kv_array(out, "test.array", {3, 7, 11});
    append_tensor(out, "dense", {256, 2}, tensor_type, 0);
    append_tensor(out, "bias", {4}, 0, 4224);
    out.resize(align_up(out.size(), 32), 0);
    out.resize(out.size() + 4240, 0);
    std::memcpy(out.data() + out.size() - 4240 + 4224, "BIAS", 4);
    return out;
}

void write_file(const std::filesystem::path & path, const std::vector<uint8_t> & bytes) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    require(stream.good(), "failed to write GGUF fixture");
}

void test_quantization_traits() {
    struct Case {
        uint32_t type;
        uint32_t block_size;
        size_t type_size;
        int64_t ne0;
        size_t row_bytes;
    };
    const std::array<Case, 12> cases = {{
        {0, 1, 4, 7, 28},
        {1, 1, 2, 7, 14},
        {30, 1, 2, 7, 14},
        {13, 256, 176, 512, 352},
        {14, 256, 210, 512, 420},
        {8, 32, 34, 64, 68},
        {16, 256, 66, 256, 66},
        {17, 256, 74, 256, 74},
        {19, 256, 50, 256, 50},
        {22, 256, 82, 256, 82},
        {20, 32, 18, 64, 36},
        {29, 256, 56, 256, 56},
    }};
    for (const Case & c : cases) {
        const auto & traits = ds41::gguf_type_traits(c.type);
        require(traits.block_size == c.block_size, "wrong block size");
        require(traits.type_size == c.type_size, "wrong type size");
        require(ds41::gguf_row_bytes(c.type, c.ne0) == c.row_bytes, "wrong row bytes");
    }
    require(ds41::gguf_tensor_bytes(14, {256, 2, 1, 1}) == 420, "wrong tensor bytes");
}

void test_synthetic_gguf() {
    const auto path = std::filesystem::path("build_v2/test_gguf_fixture.gguf");
    write_file(path, make_gguf());
    ds41::GgufLoader loader;
    const bool opened = loader.open({path.string()});
    require(opened, "synthetic GGUF rejected: " + loader.error());
    require(loader.tensors().size() == 2, "wrong tensor count");
    require(loader.shards().size() == 1, "wrong shard count");

    const TensorInfo * dense = loader.find_tensor("dense");
    require(dense != nullptr, "dense tensor missing");
    require(dense->type == 14, "wrong tensor type");
    require(dense->ne[0] == 256 && dense->ne[1] == 2, "wrong tensor shape");
    require(dense->row_bytes == 210 && dense->nbytes == 420, "wrong tensor size");
    require(dense->data != nullptr, "null tensor data pointer");

    const TensorInfo * bias = loader.find_tensor("bias");
    require(bias != nullptr, "bias tensor missing");
    require(bias->offset == 4224, "wrong tensor offset");
    require(std::memcmp(bias->data, "BIAS", 4) == 0, "wrong tensor data");

    const auto * alignment = loader.find_key("general.alignment");
    require(alignment && alignment->as_u64() == 32, "wrong uint32 KV");
    const auto * text = loader.find_key("test.string");
    require(text && text->as_string() == "hello", "wrong string KV");
    const auto * array = loader.find_key("test.array");
    require(array && array->as_array_u64() == std::vector<uint64_t>({3, 7, 11}),
            "wrong array KV");
}

std::vector<uint8_t> make_single_tensor_gguf(const std::string & name) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    append_u32(out, 3);
    append_u64(out, 1);
    append_u64(out, 1);
    append_kv_u32(out, "general.alignment", 32);
    append_tensor(out, name, {4}, 0, 0);
    out.resize(align_up(out.size(), 32), 0);
    out.resize(out.size() + 16, 0);
    return out;
}

std::vector<uint8_t> make_bad_array_count_gguf() {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    append_u32(out, 3);
    append_u64(out, 0);
    append_u64(out, 1);
    append_string(out, "bad.array");
    append_u32(out, 9);
    append_u32(out, 4);
    append_u64(out, std::numeric_limits<uint64_t>::max());
    return out;
}

std::vector<uint8_t> make_bad_dimensions_gguf() {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    append_u32(out, 3);
    append_u64(out, 1);
    append_u64(out, 0);
    append_string(out, "bad.dims");
    append_u32(out, 5);
    for (int i = 0; i < 5; ++i) {
        append_u64(out, 1);
    }
    append_u32(out, 0);
    append_u64(out, 0);
    return out;
}

std::vector<uint8_t> make_zero_dimension_gguf() {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    append_u32(out, 3);
    append_u64(out, 1);
    append_u64(out, 0);
    append_string(out, "zero.dim");
    append_u32(out, 2);
    append_u64(out, 4);
    append_u64(out, 0);
    append_u32(out, 0);
    append_u64(out, 0);
    out.resize(align_up(out.size(), 32), 0);
    return out;
}

std::vector<uint8_t> make_oversized_metadata_gguf() {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    append_u32(out, 3);
    append_u64(out, 0);
    append_u64(out, 1);
    append_string(out, "oversized.array");
    append_u32(out, 9);
    append_u32(out, 8);
    constexpr uint64_t string_count = 1100000;
    append_u64(out, string_count);
    for (uint64_t i = 0; i < string_count; ++i) {
        append_u64(out, 0);
    }
    return out;
}

void test_multi_shard_unique_tensors() {
    const auto first = std::filesystem::path("build_v2/test_gguf_shard_1.gguf");
    const auto second = std::filesystem::path("build_v2/test_gguf_shard_2.gguf");
    write_file(first, make_single_tensor_gguf("first"));
    write_file(second, make_single_tensor_gguf("second"));
    ds41::GgufLoader loader;
    require(loader.open({first.string(), second.string()}), "unique multi-shard load failed");
    require(loader.tensors().size() == 2, "unique multi-shard tensor count mismatch");
}

void test_malformed_gguf() {
    const auto path = std::filesystem::path("build_v2/test_gguf_bad.gguf");
    {
        ds41::GgufLoader loader;
        write_file(path, make_gguf(14, 3, "NOPE"));
        require(!loader.open({path.string()}), "bad magic accepted");
    }
    {
        ds41::GgufLoader loader;
        write_file(path, make_gguf(14, 2));
        require(!loader.open({path.string()}), "bad version accepted");
    }
    {
        ds41::GgufLoader loader;
        write_file(path, make_gguf(999));
        require(!loader.open({path.string()}), "unknown tensor type accepted");
    }
    {
        auto bytes = make_gguf();
        bytes.resize(bytes.size() - 100);
        ds41::GgufLoader loader;
        write_file(path, bytes);
        require(!loader.open({path.string()}), "truncated tensor data accepted");
    }
    {
        ds41::GgufLoader loader;
        write_file(path, make_bad_array_count_gguf());
        require(!loader.open({path.string()}), "invalid array count accepted");
    }
    {
        ds41::GgufLoader loader;
        write_file(path, make_bad_dimensions_gguf());
        require(!loader.open({path.string()}), "invalid dimension count accepted");
    }
    {
        ds41::GgufLoader loader;
        write_file(path, make_zero_dimension_gguf());
        require(!loader.open({path.string()}), "zero tensor dimension accepted");
    }
    {
        ds41::GgufLoader loader;
        write_file(path, make_oversized_metadata_gguf());
        require(!loader.open({path.string()}), "oversized metadata array accepted");
    }
}

std::string make_placement_json(const std::vector<uint32_t> & ids) {
    std::ostringstream out;
    out << "{\n";
    for (int layer = 0; layer < 40; ++layer) {
        out << "  \"" << layer << "\": [";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i != 0) {
                out << ", ";
            }
            out << ids[i];
        }
        out << "]" << (layer == 39 ? "\n" : ",\n");
    }
    out << "}\n";
    return out.str();
}

void write_text(const std::filesystem::path & path, const std::string & text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::trunc);
    stream << text;
    require(stream.good(), "failed to write text fixture");
}

void test_placement_and_capacities() {
    const auto path = std::filesystem::path("build_v2/test_placement.json");
    write_text(path, make_placement_json({5, 9}));
    auto plan = ds41::load_placement_json(path.string());
    require(plan.hot_order.size() == 40, "wrong placement layer count");
    require(plan.hot_order[0] == std::vector<uint32_t>({5, 9}), "wrong hot order");
    ds41::assign_placement(plan, 2, 3);
    require(plan.gpu0[0] == std::vector<uint32_t>({5, 9}), "wrong GPU0 placement");
    require(plan.gpu1[0] == std::vector<uint32_t>({0, 1, 2}), "wrong GPU1 completion");

    ds41::CapacityInput input;
    input.free_bytes = {10000, 14000};
    input.fixed_bytes = {2000, 3000};
    input.reserve_bytes = {1500, 1500};
    input.expert_bytes = 1000;
    const auto capacity = ds41::compute_capacities(input);
    require(capacity.counts[0] == 6 && capacity.counts[1] == 9,
            "wrong asymmetric capacities");

    input.free_bytes = {1000, 14000};
    input.fixed_bytes = {500, 3000};
    input.reserve_bytes = {600, 1500};
    require(ds41::compute_capacities(input).counts[0] == 0,
            "negative usable memory was not clamped");

    input.free_bytes = {1000000, 1000000};
    input.fixed_bytes = {0, 0};
    input.reserve_bytes = {0, 0};
    const auto saturated = ds41::compute_capacities(input);
    require(saturated.counts[0] == 384 && saturated.counts[1] == 0,
            "combined expert count cap not enforced");
}

void test_invalid_placement() {
    const auto path = std::filesystem::path("build_v2/test_placement_bad.json");
    bool rejected = false;
    try {
        write_text(path, make_placement_json({1, 1}));
        (void) ds41::load_placement_json(path.string());
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "duplicate expert ID accepted");

    rejected = false;
    try {
        write_text(path, make_placement_json({384}));
        (void) ds41::load_placement_json(path.string());
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "out-of-range expert ID accepted");
}

std::vector<std::string> model_shard_paths(const std::string & directory = "models/UD-IQ1_M") {
    std::vector<std::string> paths;
    for (int i = 1; i <= 5; ++i) {
        char name[128];
        std::snprintf(name, sizeof(name),
                      "%s/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-%05d-of-00005.gguf",
                      directory.c_str(), i);
        paths.emplace_back(name);
    }
    return paths;
}

void test_real_metadata() {
    ds41::GgufLoader loader;
    const bool metadata_opened = loader.open({model_shard_paths().front()});
    require(metadata_opened, "metadata shard rejected: " + loader.error());
    const auto tokenizer = loader.tokenizer_metadata();
    require(tokenizer.model == "gpt2", "wrong tokenizer model");
    require(tokenizer.pre == "joyai-llm", "wrong tokenizer pre type");
    require(tokenizer.tokens.size() == 129280, "wrong token count");
    require(tokenizer.token_types.size() == 129280, "wrong token type count");
    require(tokenizer.merges.size() == 127741, "wrong merge count");
    require(tokenizer.bos_id == 0 && tokenizer.eos_id == 1 && tokenizer.pad_id == 1,
            "wrong special token IDs");

    const auto model = loader.model_metadata();
    require(model.architecture == "deepseek41", "wrong architecture");
    require(model.alignment == 32, "wrong alignment");
    require(model.layer_count == 40, "wrong layer count");
    require(model.expert_count == 384, "wrong expert count");
    require(model.expert_ffn == 2304, "wrong expert FFN size");
    require(model.embedding_size == 5120, "wrong embedding size");
    loader.close();

    const bool opened = loader.open(model_shard_paths());
    require(opened, "model shards rejected: " + loader.error());
    require(loader.tensors().size() == 1043, "wrong total tensor count");
    const TensorInfo * engram = loader.find_tensor("per_layer_token_embd.weight");
    require(engram != nullptr, "Engram tensor missing");
    require(engram->type == 20 && engram->ne[0] == 256 && engram->ne[1] == 768022850,
            "wrong Engram tensor metadata");
    require(engram->nbytes == 110595290400ULL, "wrong Engram tensor bytes");
    size_t expert_tensors = 0;
    for (const auto & tensor : loader.tensors()) {
        if (tensor.name.find(".ffn_gate_exps.") != std::string::npos ||
            tensor.name.find(".ffn_up_exps.") != std::string::npos ||
            tensor.name.find(".ffn_down_exps.") != std::string::npos) {
            ++expert_tensors;
        }
    }
    require(expert_tensors == 120, "wrong expert tensor count");

    auto placement = ds41::load_placement_json("models/UD-IQ1_M/ds41_expert_placement.json");
    require(placement.hot_order.size() == 40, "wrong real placement layer count");
    for (const auto & layer : placement.hot_order) {
        require(layer.size() == 312, "wrong real hot expert count");
    }
    ds41::assign_placement(placement, 112, 144);
    require(placement.gpu0[0].size() == 112 && placement.gpu1[0].size() == 144,
            "wrong real asymmetric split");
}

void test_real_load(const std::string & directory) {
    const auto load_started = std::chrono::steady_clock::now();
    ds41::GgufLoader loader;
    const bool opened = loader.open(model_shard_paths(directory));
    require(opened, "model load rejected: " + loader.error());

    ds41::LoadOptions options;
    options.placement_json = directory + "/ds41_expert_placement.json";
    ds41::ModelWeights weights;
    const bool loaded = weights.load(loader, options);
    require(loaded, "GPU weight load failed: " + weights.error());
    const auto load_finished = std::chrono::steady_clock::now();
    const double total_seconds = std::chrono::duration<double>(load_finished - load_started).count();
    const auto & stats = weights.stats();
    const double expert_mib = stats.resident_counts[0] > 0
        ? static_cast<double>(stats.expert_bytes[0]) / stats.resident_counts[0] / 1048576.0
        : 0.0;
    std::printf("V2-M1 load %.3f s (parse + weights %.3f s, fixed %.3f s, experts %.3f s), "
                "experts GPU0=%u GPU1=%u total=%u, "
                "free GPU0=%.0f MiB GPU1=%.0f MiB, expert %.2f MiB, "
                "MemAvailable min %.0f / final %.0f MiB\n",
                total_seconds, stats.load_seconds, stats.fixed_seconds, stats.expert_seconds,
                stats.resident_counts[0], stats.resident_counts[1],
                stats.resident_counts[0] + stats.resident_counts[1],
                stats.free_bytes[0] / 1048576.0, stats.free_bytes[1] / 1048576.0,
                expert_mib, stats.min_mem_available_bytes / 1048576.0,
                stats.mem_available_bytes / 1048576.0);
    require(total_seconds <= 60.0, "model parse and load exceeded 60 seconds");
    require(stats.load_seconds <= 60.0, "model weight load exceeded 60 seconds");
    require(stats.missing_expert_refs == 0, "expert pointer resolution has gaps");
    require(stats.resident_counts[0] + stats.resident_counts[1] >= 245,
            "resident expert total is below the accepted physical minimum");
    require(stats.min_mem_available_bytes >= 16ULL * 1024 * 1024 * 1024,
            "minimum RAM guard was violated");
    require(stats.mem_available_bytes >= 16ULL * 1024 * 1024 * 1024,
            "RAM guard was violated");
    for (size_t rank = 0; rank < 2; ++rank) {
        require(weights.free_bytes()[rank] >= options.kv_bytes + options.workspace_bytes +
                                                   options.safety_bytes,
                "GPU reserve was violated");
    }

    for (uint32_t layer = 0; layer < ds41::kLayerCount; ++layer) {
        for (uint32_t id = 0; id < ds41::kExpertCount; ++id) {
            const auto & expert = weights.expert(layer, id);
            require(expert.host_gate && expert.host_up && expert.host_down,
                    "CPU expert pointer missing");
            if (expert.location == ds41::ExpertLocation::Gpu0) {
                require(expert.device_gate && expert.device_up && expert.device_down,
                        "GPU0 expert pointer missing");
            } else if (expert.location == ds41::ExpertLocation::Gpu1) {
                require(expert.device_gate && expert.device_up && expert.device_down,
                        "GPU1 expert pointer missing");
            }
        }
    }

    std::array<uint8_t, 64> device_bytes {};
    const auto * norm0 = weights.fixed_tensor(0, 0, "attn_norm.weight");
    const auto * norm1 = weights.fixed_tensor(0, 1, "attn_norm.weight");
    require(norm0 && norm1 && norm0->data && norm1->data, "fixed norm tensor missing");
    require(norm0->data == norm1->data, "mirrored norm tensor is not shared");
    require(cudaSetDevice(0) == cudaSuccess &&
                cudaMemcpy(device_bytes.data(), norm0->data, device_bytes.size(),
                           cudaMemcpyDeviceToHost) == cudaSuccess,
            "GPU 0 peer readback failed");
    require(std::memcmp(device_bytes.data(), norm0->source->data, device_bytes.size()) == 0,
            "mirrored norm peer data mismatch");
    const auto * q0 = weights.fixed_tensor(0, 0, "attn_q_b.weight");
    const auto * q1 = weights.fixed_tensor(0, 1, "attn_q_b.weight");
    require(q0 && q1 && q0->ne[1] == 16384 && q1->ne[1] == 16384,
            "attention column split is wrong");
    const auto * shared0 = weights.fixed_tensor(0, 0, "ffn_up_shexp.weight");
    const auto * shared1 = weights.fixed_tensor(0, 1, "ffn_up_shexp.weight");
    require(shared0 && shared1 && shared0->ne[1] == 1280 && shared1->ne[1] == 1024,
            "shared expert split is wrong");
    const auto * output_a = weights.fixed_tensor(0, 0, "attn_output_a.weight");
    require(output_a && output_a->ne[0] == 4096 && output_a->ne[1] == 1024 &&
                output_a->ne[2] == 4,
            "attention output-a split is wrong");
    const auto * output_b0 = weights.fixed_tensor(0, 0, "attn_output_b.weight");
    const auto * output_b1 = weights.fixed_tensor(0, 1, "attn_output_b.weight");
    require(output_b0 && output_b1 && output_b0->ne[0] == 4096 &&
                output_b1->ne[0] == 4096,
            "attention output-b row split is wrong");
    const auto * sinks = weights.fixed_tensor(0, 0, "attn_sinks.weight");
    require(sinks && sinks->ne[0] == 32 && sinks->nbytes == 128,
            "attention sink split is wrong");
    require(cudaSetDevice(0) == cudaSuccess &&
                cudaMemcpy(device_bytes.data(), sinks->data, device_bytes.size(),
                           cudaMemcpyDeviceToHost) == cudaSuccess,
            "sink device readback failed");
    require(std::memcmp(device_bytes.data(), sinks->source->data, device_bytes.size()) == 0,
            "sink split data mismatch");
    const auto * down0 = weights.fixed_tensor(0, 0, "ffn_down_shexp.weight");
    const auto * down1 = weights.fixed_tensor(0, 1, "ffn_down_shexp.weight");
    require(down0 && down1, "shared down tensor missing");
    require(cudaSetDevice(1) == cudaSuccess &&
                cudaMemcpy(device_bytes.data(), down1->data, device_bytes.size(),
                           cudaMemcpyDeviceToHost) == cudaSuccess,
            "shared down device readback failed");
    const size_t down_source_offset = ds41::gguf_row_bytes(down1->source->type, 1280);
    require(std::memcmp(device_bytes.data(), down1->source->data + down_source_offset,
                        device_bytes.size()) == 0,
            "shared down row split data mismatch");
    require(weights.global_tensor(0, "token_embd.weight") != nullptr,
            "token embedding missing");
    const auto * output0 = weights.global_tensor(0, "output.weight");
    const auto * output1 = weights.global_tensor(1, "output.weight");
    require(output0 && output1 && output0->ne[1] == 80640 && output1->ne[1] == 48640,
            "output vocabulary split is wrong");

    std::puts("v2-test-loader load PASS");
}

void write_topology_file(const std::filesystem::path & path, const std::string & value) {
    std::ofstream stream(path);
    require(static_cast<bool>(stream), "cannot write synthetic topology file");
    stream << value << '\n';
}

void test_cpu_topology() {
    const auto root = std::filesystem::temp_directory_path() / "ds41_cpu_topology_unit";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root / "cpu", ec);
    std::filesystem::create_directories(root / "node" / "node0", ec);
    std::filesystem::create_directories(root / "node" / "node1", ec);
    for (int cpu = 0; cpu < 4; ++cpu) {
        const auto topo = root / "cpu" / ("cpu" + std::to_string(cpu)) / "topology";
        std::filesystem::create_directories(topo, ec);
        const int core = cpu % 2;
        const int sibling = cpu < 2 ? cpu + 2 : cpu - 2;
        write_topology_file(topo / "core_id", std::to_string(core));
        write_topology_file(topo / "physical_package_id", "0");
        write_topology_file(topo / "thread_siblings_list",
                            std::to_string(cpu) + "," + std::to_string(sibling));
    }
    write_topology_file(root / "node" / "node0" / "cpulist", "0-1");
    write_topology_file(root / "node" / "node1" / "cpulist", "2-3");

    const auto topology = ds41::read_cpu_topology(
        (root / "cpu").string(), (root / "node").string());
    require(topology.size() == 4, "synthetic topology has wrong CPU count");
    require(topology[0].numa_node == 0 && topology[2].numa_node == 1,
            "synthetic NUMA mapping is wrong");

    const auto selected = ds41::select_physical_cpus(topology, 4);
    require(selected.size() == 2, "SMT siblings were selected twice");
    require(selected[0] == 0 && selected[1] == 1,
            "physical core selection must prefer NUMA node 0");
    std::set<int> unique_cpus(selected.begin(), selected.end());
    require(unique_cpus.size() == selected.size(), "duplicate logical CPU selected");
    std::filesystem::remove_all(root, ec);
    std::puts("v2-test-loader cpu topology PASS");
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "--smoke") == 0) {
            std::puts("v2-test-loader smoke PASS");
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--unit") == 0) {
            test_quantization_traits();
            test_synthetic_gguf();
            test_multi_shard_unique_tensors();
            test_malformed_gguf();
            test_placement_and_capacities();
            test_invalid_placement();
            test_cpu_topology();
            std::puts("v2-test-loader unit PASS");
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--metadata") == 0) {
            test_real_metadata();
            std::puts("v2-test-loader metadata PASS");
            return 0;
        }
        if (argc == 3 && std::strcmp(argv[1], "--load") == 0) {
            test_real_load(argv[2]);
            return 0;
        }
        std::puts("v2-test-loader: no test selected");
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "v2-test-loader FAIL: " << e.what() << '\n';
        return 1;
    }
}
