#include "gguf_loader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace ds41 {
namespace {

constexpr uint32_t kU8 = 0;
constexpr uint32_t kI8 = 1;
constexpr uint32_t kU16 = 2;
constexpr uint32_t kI16 = 3;
constexpr uint32_t kU32 = 4;
constexpr uint32_t kI32 = 5;
constexpr uint32_t kF32 = 6;
constexpr uint32_t kBool = 7;
constexpr uint32_t kString = 8;
constexpr uint32_t kArray = 9;
constexpr uint32_t kU64 = 10;
constexpr uint32_t kI64 = 11;
constexpr uint32_t kF64 = 12;
constexpr size_t kMaxMetadataBytes = 32 * 1024 * 1024;

size_t metadata_type_size(uint32_t type) {
    switch (type) {
        case kU8: case kI8: case kBool: return 1;
        case kU16: case kI16: return 2;
        case kU32: case kI32: case kF32: return 4;
        case kU64: case kI64: case kF64: return 8;
        default: return 0;
    }
}

class Cursor {
public:
    Cursor(const uint8_t * base, size_t size, size_t position = 0)
        : base_(base), size_(size), position_(position) {}

    size_t position() const { return position_; }
    size_t remaining() const { return size_ - position_; }

    void require(size_t count) const {
        if (count > remaining()) {
            throw std::runtime_error("GGUF metadata exceeds shard size");
        }
    }

    const uint8_t * take(size_t count) {
        require(count);
        const uint8_t * result = base_ + position_;
        position_ += count;
        return result;
    }

    uint32_t u32() {
        const auto * p = take(4);
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    uint64_t u64() {
        const auto * p = take(8);
        uint64_t value = 0;
        for (int i = 7; i >= 0; --i) {
            value = (value << 8) | p[i];
        }
        return value;
    }

    std::string string(size_t * budget = nullptr) {
        const uint64_t length = u64();
        if (length > remaining()) {
            throw std::runtime_error("GGUF string exceeds shard size");
        }
        if (budget != nullptr) {
            if (length > *budget) {
                throw std::runtime_error("GGUF metadata exceeds memory budget");
            }
            *budget -= static_cast<size_t>(length);
        }
        const auto * p = take(static_cast<size_t>(length));
        return std::string(reinterpret_cast<const char *>(p), static_cast<size_t>(length));
    }

private:
    const uint8_t * base_;
    size_t size_;
    size_t position_;
};

GgufValue parse_value(Cursor & cursor, uint32_t type, size_t & memory_budget) {
    GgufValue value;
    value.type = type;
    if (type == kString) {
        value.text = cursor.string(&memory_budget);
        return value;
    }
    if (type == kArray) {
        value.is_array = true;
        value.element_type = cursor.u32();
        value.count = cursor.u64();
        if (value.element_type == kArray) {
            throw std::runtime_error("nested GGUF arrays are not supported");
        }
        if (value.element_type == kString) {
            if (value.count > cursor.remaining() / 8) {
                throw std::runtime_error("GGUF string array count exceeds shard size");
            }
            if (value.count > memory_budget / sizeof(std::string)) {
                throw std::runtime_error("GGUF metadata exceeds memory budget");
            }
            const size_t string_bytes = static_cast<size_t>(value.count) * sizeof(std::string);
            memory_budget -= string_bytes;
            value.strings.reserve(static_cast<size_t>(value.count));
            for (uint64_t i = 0; i < value.count; ++i) {
                value.strings.push_back(cursor.string(&memory_budget));
            }
            return value;
        }
        const size_t element_size = metadata_type_size(value.element_type);
        if (element_size == 0) {
            throw std::runtime_error("unknown GGUF array element type");
        }
        if (value.count > cursor.remaining() / element_size) {
            throw std::runtime_error("GGUF array exceeds shard size");
        }
        const size_t byte_count = static_cast<size_t>(value.count) * element_size;
        if (byte_count > memory_budget ||
            value.count > (memory_budget - byte_count) / sizeof(uint64_t)) {
            throw std::runtime_error("GGUF metadata exceeds memory budget");
        }
        memory_budget -= byte_count + static_cast<size_t>(value.count) * sizeof(uint64_t);
        const auto * data = cursor.take(byte_count);
        value.bytes.assign(data, data + byte_count);
        return value;
    }
    const size_t byte_count = metadata_type_size(type);
    if (byte_count == 0) {
        throw std::runtime_error("unknown GGUF metadata type");
    }
    if (byte_count > memory_budget) {
        throw std::runtime_error("GGUF metadata exceeds memory budget");
    }
    memory_budget -= byte_count;
    const auto * data = cursor.take(byte_count);
    value.bytes.assign(data, data + byte_count);
    return value;
}

template <typename T>
T read_scalar(const GgufValue & value) {
    if (value.is_array || value.bytes.size() != sizeof(T)) {
        throw std::runtime_error("GGUF scalar size mismatch");
    }
    T result;
    std::memcpy(&result, value.bytes.data(), sizeof(result));
    return result;
}

template <typename T>
T read_array_element(const uint8_t * data) {
    T result;
    std::memcpy(&result, data, sizeof(result));
    return result;
}

size_t align_up(size_t value, size_t alignment) {
    if (alignment == 0) {
        throw std::runtime_error("zero GGUF alignment");
    }
    return (value + alignment - 1) / alignment * alignment;
}

} // namespace

const GgufTypeTraits & gguf_type_traits(uint32_t type) {
    static const std::unordered_map<uint32_t, GgufTypeTraits> table = {
        {0, {1, 4}},    // F32
        {1, {1, 2}},    // F16
        {8, {32, 34}},  // Q8_0
        {13, {256, 176}}, // Q5_K
        {14, {256, 210}}, // Q6_K
        {16, {256, 66}},  // IQ2_XXS
        {17, {256, 74}},  // IQ2_XS
        {19, {256, 50}},  // IQ1_S
        {20, {32, 18}},   // IQ4_NL
        {22, {256, 82}},  // IQ2_S
        {29, {256, 56}},  // IQ1_M
        {30, {1, 2}},     // BF16
    };
    const auto it = table.find(type);
    if (it == table.end()) {
        throw std::runtime_error("unsupported GGUF tensor type " + std::to_string(type));
    }
    return it->second;
}

size_t gguf_row_bytes(uint32_t type, int64_t ne0) {
    if (ne0 < 0) {
        throw std::runtime_error("negative GGUF row size");
    }
    const auto & traits = gguf_type_traits(type);
    if (traits.block_size > 1 && ne0 % traits.block_size != 0) {
        throw std::runtime_error("GGUF row is not divisible by block size");
    }
    const uint64_t blocks = traits.block_size == 1 ? static_cast<uint64_t>(ne0)
                                                   : static_cast<uint64_t>(ne0) / traits.block_size;
    if (blocks > std::numeric_limits<size_t>::max() / traits.type_size) {
        throw std::runtime_error("GGUF row byte count overflows");
    }
    return static_cast<size_t>(blocks) * traits.type_size;
}

size_t gguf_tensor_bytes(uint32_t type, const std::array<int64_t, 4> & ne) {
    size_t result = gguf_row_bytes(type, ne[0]);
    for (size_t i = 1; i < ne.size(); ++i) {
        if (ne[i] < 0) {
            throw std::runtime_error("negative GGUF dimension");
        }
        const uint64_t dimension = static_cast<uint64_t>(ne[i]);
        if (dimension != 0 && result > std::numeric_limits<size_t>::max() / dimension) {
            throw std::runtime_error("GGUF tensor byte count overflows");
        }
        result *= static_cast<size_t>(dimension);
    }
    return result;
}

uint64_t GgufValue::as_u64() const {
    switch (type) {
        case kU8: return read_scalar<uint8_t>(*this);
        case kI8: return static_cast<uint64_t>(read_scalar<int8_t>(*this));
        case kU16: return read_scalar<uint16_t>(*this);
        case kI16: return static_cast<uint64_t>(read_scalar<int16_t>(*this));
        case kU32: return read_scalar<uint32_t>(*this);
        case kI32: return static_cast<uint64_t>(read_scalar<int32_t>(*this));
        case kU64: return read_scalar<uint64_t>(*this);
        case kI64: return static_cast<uint64_t>(read_scalar<int64_t>(*this));
        case kBool: return as_bool() ? 1 : 0;
        default: throw std::runtime_error("GGUF value is not an integer");
    }
}

int64_t GgufValue::as_i64() const {
    switch (type) {
        case kI8: return read_scalar<int8_t>(*this);
        case kI16: return read_scalar<int16_t>(*this);
        case kI32: return read_scalar<int32_t>(*this);
        case kI64: return read_scalar<int64_t>(*this);
        default: return static_cast<int64_t>(as_u64());
    }
}

double GgufValue::as_f64() const {
    if (type == kF32) {
        return read_scalar<float>(*this);
    }
    if (type == kF64) {
        return read_scalar<double>(*this);
    }
    throw std::runtime_error("GGUF value is not floating point");
}

bool GgufValue::as_bool() const {
    if (type != kBool || bytes.size() != 1) {
        throw std::runtime_error("GGUF value is not boolean");
    }
    return bytes[0] != 0;
}

const std::string & GgufValue::as_string() const {
    if (type != kString) {
        throw std::runtime_error("GGUF value is not a string");
    }
    return text;
}

const std::vector<std::string> & GgufValue::as_array_strings() const {
    if (!is_array || element_type != kString) {
        throw std::runtime_error("GGUF value is not a string array");
    }
    return strings;
}

std::vector<uint64_t> GgufValue::as_array_u64() const {
    if (!is_array || element_type == kString) {
        throw std::runtime_error("GGUF value is not a numeric array");
    }
    const size_t element_size = metadata_type_size(element_type);
    if (element_size == 0 || bytes.size() % element_size != 0 ||
        bytes.size() / element_size != count) {
        throw std::runtime_error("GGUF numeric array size mismatch");
    }
    std::vector<uint64_t> result;
    result.reserve(static_cast<size_t>(count));
    for (size_t offset = 0; offset < bytes.size(); offset += element_size) {
        const uint8_t * data = bytes.data() + offset;
        switch (element_type) {
            case kU8: result.push_back(read_array_element<uint8_t>(data)); break;
            case kI8: result.push_back(static_cast<uint64_t>(read_array_element<int8_t>(data))); break;
            case kU16: result.push_back(read_array_element<uint16_t>(data)); break;
            case kI16: result.push_back(static_cast<uint64_t>(read_array_element<int16_t>(data))); break;
            case kU32: result.push_back(read_array_element<uint32_t>(data)); break;
            case kI32: result.push_back(static_cast<uint64_t>(read_array_element<int32_t>(data))); break;
            case kU64: result.push_back(read_array_element<uint64_t>(data)); break;
            case kI64: result.push_back(static_cast<uint64_t>(read_array_element<int64_t>(data))); break;
            default: throw std::runtime_error("unsupported GGUF numeric array element");
        }
    }
    return result;
}

GgufLoader::~GgufLoader() {
    close();
}

void GgufLoader::close() {
    for (auto & shard : shards_) {
        if (shard.base != nullptr) {
            ::munmap(shard.base, shard.size);
            shard.base = nullptr;
        }
        if (shard.fd >= 0) {
            ::close(shard.fd);
            shard.fd = -1;
        }
    }
    shards_.clear();
    tensors_.clear();
    tensor_index_.clear();
    metadata_.clear();
}

bool GgufLoader::open(const std::vector<std::string> & paths) {
    error_.clear();
    close();
    if (paths.empty()) {
        set_error("no GGUF shards supplied");
        return false;
    }
    try {
        std::unordered_set<std::string> names;
        for (const auto & path : paths) {
            const size_t first_tensor = tensors_.size();
            if (!parse_shard(path)) {
                close();
                return false;
            }
            for (size_t i = first_tensor; i < tensors_.size(); ++i) {
                const auto & name = tensors_[i].name;
                if (!names.insert(name).second) {
                    throw std::runtime_error("duplicate GGUF tensor " + name);
                }
            }
        }
        return true;
    } catch (const std::exception & e) {
        set_error(e.what());
        close();
        return false;
    }
}

bool GgufLoader::parse_shard(const std::string & path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        set_error("open " + path + ": " + std::strerror(errno));
        return false;
    }
    struct stat status {};
    if (::fstat(fd, &status) != 0 || status.st_size <= 0) {
        set_error("fstat " + path + ": " + std::strerror(errno));
        ::close(fd);
        return false;
    }
    const size_t size = static_cast<size_t>(status.st_size);
    void * mapping = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    if (mapping == MAP_FAILED) {
        set_error("mmap " + path + ": " + std::strerror(errno));
        ::close(fd);
        return false;
    }

    GgufShard shard;
    shard.path = path;
    shard.fd = fd;
    shard.base = static_cast<uint8_t *>(mapping);
    shard.size = size;
    shards_.push_back(shard);

    try {
        Cursor cursor(shard.base, size);
        if (cursor.remaining() < 4 || std::memcmp(cursor.take(4), "GGUF", 4) != 0) {
            throw std::runtime_error("invalid GGUF magic in " + path);
        }
        if (cursor.u32() != 3) {
            throw std::runtime_error("unsupported GGUF version in " + path);
        }
        const uint64_t tensor_count = cursor.u64();
        const uint64_t metadata_count = cursor.u64();
        if (tensor_count > 1000000 || metadata_count > 1000000) {
            throw std::runtime_error("unreasonable GGUF counts in " + path);
        }

        uint32_t alignment = 32;
        size_t memory_budget = kMaxMetadataBytes;
        for (uint64_t i = 0; i < metadata_count; ++i) {
            constexpr size_t key_overhead = 128;
            if (memory_budget < key_overhead) {
                throw std::runtime_error("GGUF metadata exceeds memory budget");
            }
            memory_budget -= key_overhead;
            const std::string key = cursor.string(&memory_budget);
            const uint32_t type = cursor.u32();
            GgufValue value = parse_value(cursor, type, memory_budget);
            if (key == "general.alignment") {
                alignment = static_cast<uint32_t>(value.as_u64());
            }
            metadata_.emplace(std::move(key), std::move(value));
        }
        if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > (1u << 20)) {
            throw std::runtime_error("invalid GGUF alignment in " + path);
        }

        std::vector<TensorInfo> local_tensors;
        local_tensors.reserve(static_cast<size_t>(tensor_count));
        for (uint64_t i = 0; i < tensor_count; ++i) {
            TensorInfo tensor;
            tensor.name = cursor.string();
            const uint32_t dimensions = cursor.u32();
            if (dimensions == 0 || dimensions > tensor.ne.size()) {
                throw std::runtime_error("GGUF tensor dimension count is invalid: " + tensor.name);
            }
            for (uint32_t d = 0; d < dimensions; ++d) {
                const uint64_t dimension = cursor.u64();
                if (dimension == 0 ||
                    dimension > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    throw std::runtime_error("GGUF dimension is invalid: " + tensor.name);
                }
                tensor.ne[d] = static_cast<int64_t>(dimension);
            }
            tensor.type = cursor.u32();
            tensor.offset = cursor.u64();
            tensor.row_bytes = gguf_row_bytes(tensor.type, tensor.ne[0]);
            tensor.nbytes = gguf_tensor_bytes(tensor.type, tensor.ne);
            tensor.shard_index = shards_.size() - 1;
            local_tensors.push_back(std::move(tensor));
        }

        shard.data_offset = align_up(cursor.position(), alignment);
        for (auto & tensor : local_tensors) {
            if (tensor.offset > size || shard.data_offset > size - tensor.offset) {
                throw std::runtime_error("GGUF tensor offset exceeds shard: " + tensor.name);
            }
            const size_t absolute = shard.data_offset + static_cast<size_t>(tensor.offset);
            if (tensor.nbytes > size - absolute) {
                throw std::runtime_error("GGUF tensor data exceeds shard: " + tensor.name);
            }
            tensor.data = shard.base + absolute;
            tensor_index_.emplace(tensor.name, tensors_.size());
            tensors_.push_back(std::move(tensor));
        }
        ::madvise(shard.base, size, MADV_RANDOM);
        return true;
    } catch (const std::exception & e) {
        set_error(e.what());
        return false;
    }
}

TokenizerMetadata GgufLoader::tokenizer_metadata() const {
    const auto require_key = [this](const std::string & key) -> const GgufValue * {
        const auto * value = find_key(key);
        if (value == nullptr) {
            throw std::runtime_error("missing GGUF key " + key);
        }
        return value;
    };
    TokenizerMetadata result;
    result.model = require_key("tokenizer.ggml.model")->as_string();
    result.pre = require_key("tokenizer.ggml.pre")->as_string();
    result.tokens = require_key("tokenizer.ggml.tokens")->as_array_strings();
    result.merges = require_key("tokenizer.ggml.merges")->as_array_strings();
    const auto types = require_key("tokenizer.ggml.token_type")->as_array_u64();
    result.token_types.reserve(types.size());
    for (uint64_t type : types) {
        if (type > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("token type exceeds int32 range");
        }
        result.token_types.push_back(static_cast<int32_t>(type));
    }
    result.bos_id = require_key("tokenizer.ggml.bos_token_id")->as_u64();
    result.eos_id = require_key("tokenizer.ggml.eos_token_id")->as_u64();
    result.pad_id = require_key("tokenizer.ggml.padding_token_id")->as_u64();
    if (result.tokens.size() != result.token_types.size()) {
        throw std::runtime_error("tokenizer token/type count mismatch");
    }
    return result;
}

ModelMetadata GgufLoader::model_metadata() const {
    const auto require_key = [this](const std::string & key) -> const GgufValue * {
        const auto * value = find_key(key);
        if (value == nullptr) {
            throw std::runtime_error("missing GGUF key " + key);
        }
        return value;
    };
    ModelMetadata result;
    result.architecture = require_key("general.architecture")->as_string();
    if (const auto * alignment = find_key("general.alignment")) {
        result.alignment = static_cast<uint32_t>(alignment->as_u64());
    }
    result.layer_count = static_cast<uint32_t>(require_key("deepseek41.block_count")->as_u64());
    result.expert_count = static_cast<uint32_t>(require_key("deepseek41.expert_count")->as_u64());
    result.expert_ffn = static_cast<uint32_t>(require_key("deepseek41.expert_feed_forward_length")->as_u64());
    result.embedding_size = static_cast<uint32_t>(require_key("deepseek41.embedding_length")->as_u64());
    return result;
}

const TensorInfo * GgufLoader::find_tensor(const std::string & name) const {
    const auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

const GgufValue * GgufLoader::find_key(const std::string & key) const {
    const auto it = metadata_.find(key);
    return it == metadata_.end() ? nullptr : &it->second;
}

void GgufLoader::set_error(const std::string & message) {
    error_ = message;
}

} // namespace ds41
