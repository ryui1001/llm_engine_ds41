#pragma once

#include "gguf_loader.hpp"
#include "model_weights.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ds41 {

struct DecodeOptions {
    size_t max_seq_len = 204800;
    bool use_graph = true;
    bool enable_cpu_moe = true;
    uint32_t cpu_threads = 32;
};

struct DecodeResult {
    std::vector<uint32_t> token_ids;
    std::vector<float> logits;
    double forward_ms = 0.0;
};

class DecodeEngine {
public:
    DecodeEngine();
    ~DecodeEngine();
    DecodeEngine(const DecodeEngine &) = delete;
    DecodeEngine & operator=(const DecodeEngine &) = delete;

    bool initialize(const GgufLoader & loader, const ModelWeights & weights,
                    const DecodeOptions & options);
    bool forward(const std::vector<uint32_t> & tokens, uint32_t position,
                 DecodeResult & result);
    bool reset_sequence();
    const std::string & error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ds41
