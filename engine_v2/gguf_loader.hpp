#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ds41 {

struct GgufTypeTraits {
    uint32_t block_size;
    size_t type_size;
};

const GgufTypeTraits & gguf_type_traits(uint32_t type);
size_t gguf_row_bytes(uint32_t type, int64_t ne0);
size_t gguf_tensor_bytes(uint32_t type, const std::array<int64_t, 4> & ne);

struct GgufValue {
    uint32_t type = 0;
    uint32_t element_type = 0;
    uint64_t count = 0;
    bool is_array = false;
    std::string text;
    std::vector<std::string> strings;
    std::vector<uint8_t> bytes;

    uint64_t as_u64() const;
    int64_t as_i64() const;
    double as_f64() const;
    bool as_bool() const;
    const std::string & as_string() const;
    const std::vector<std::string> & as_array_strings() const;
    std::vector<uint64_t> as_array_u64() const;
};

struct TokenizerMetadata {
    std::string model;
    std::string pre;
    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    std::vector<std::string> merges;
    uint64_t bos_id = 0;
    uint64_t eos_id = 0;
    uint64_t pad_id = 0;
};

struct ModelMetadata {
    std::string architecture;
    uint32_t alignment = 32;
    uint32_t layer_count = 0;
    uint32_t expert_count = 0;
    uint32_t expert_ffn = 0;
    uint32_t embedding_size = 0;
};

struct TensorInfo {
    std::string name;
    uint32_t type = 0;
    std::array<int64_t, 4> ne = {1, 1, 1, 1};
    uint64_t offset = 0;
    const uint8_t * data = nullptr;
    size_t row_bytes = 0;
    size_t nbytes = 0;
    size_t shard_index = 0;
};

struct GgufShard {
    std::string path;
    int fd = -1;
    uint8_t * base = nullptr;
    size_t size = 0;
    size_t data_offset = 0;
};

class GgufLoader {
public:
    GgufLoader() = default;
    ~GgufLoader();
    GgufLoader(const GgufLoader &) = delete;
    GgufLoader & operator=(const GgufLoader &) = delete;

    bool open(const std::vector<std::string> & paths);
    void close();
    const std::string & error() const { return error_; }

    const TensorInfo * find_tensor(const std::string & name) const;
    const GgufValue * find_key(const std::string & key) const;
    TokenizerMetadata tokenizer_metadata() const;
    ModelMetadata model_metadata() const;
    const std::vector<TensorInfo> & tensors() const { return tensors_; }
    const std::vector<GgufShard> & shards() const { return shards_; }

private:
    bool parse_shard(const std::string & path);
    void set_error(const std::string & message);

    std::vector<GgufShard> shards_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, GgufValue> metadata_;
    std::unordered_map<std::string, size_t> tensor_index_;
    std::string error_;
};

} // namespace ds41
