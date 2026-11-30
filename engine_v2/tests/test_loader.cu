#include "gguf_loader.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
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
        {22, 256, 90, 256, 90},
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
    require(loader.open({path.string()}), "synthetic GGUF rejected: " + loader.error());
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
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "--smoke") == 0) {
            std::puts("v2-test-loader smoke PASS");
            return 0;
        }
        if (argc != 2 || std::strcmp(argv[1], "--unit") != 0) {
            std::puts("v2-test-loader: no test selected");
            return 0;
        }
        test_quantization_traits();
        test_synthetic_gguf();
        test_malformed_gguf();
        std::puts("v2-test-loader unit PASS");
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "v2-test-loader unit FAIL: " << e.what() << '\n';
        return 1;
    }
}
