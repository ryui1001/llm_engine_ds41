#include "quant_types.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_quant_types() {
    using ds41::quant::QuantType;
    require(ds41::quant::block_bytes(QuantType::F32) == 4, "wrong F32 block size");
    require(ds41::quant::block_bytes(QuantType::F16) == 2, "wrong F16 block size");
    require(ds41::quant::block_bytes(QuantType::BF16) == 2, "wrong BF16 block size");
    require(ds41::quant::block_bytes(QuantType::Q8_0) == 34, "wrong Q8_0 block size");
    require(ds41::quant::block_bytes(QuantType::Q6_K) == 210, "wrong Q6_K block size");
    require(ds41::quant::block_bytes(QuantType::Q5_K) == 176, "wrong Q5_K block size");
    require(ds41::quant::block_bytes(QuantType::IQ4_NL) == 18, "wrong IQ4_NL block size");
    require(ds41::quant::block_bytes(QuantType::IQ1_S) == 50, "wrong IQ1_S block size");
    require(ds41::quant::block_bytes(QuantType::IQ1_M) == 56, "wrong IQ1_M block size");
    require(ds41::quant::block_bytes(QuantType::IQ2_XS) == 74, "wrong IQ2_XS block size");
    require(ds41::quant::block_bytes(QuantType::IQ2_XXS) == 66, "wrong IQ2_XXS block size");
    require(ds41::quant::block_bytes(QuantType::IQ2_S) == 82, "wrong IQ2_S block size");
    require(ds41::quant::block_bytes(QuantType::Q8_K) == 292, "wrong Q8_K block size");
    require(ds41::quant::quant_row_bytes(QuantType::Q8_0, 64) == 68,
            "wrong Q8_0 row bytes");
    require(ds41::quant::quant_row_bytes(QuantType::Q6_K, 512) == 420,
            "wrong Q6_K row bytes");
    require(ds41::quant::quant_row_bytes(QuantType::Q8_K, 256) == 292,
            "wrong Q8_K row bytes");
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--unit") {
            test_quant_types();
            std::puts("v2-test-decode unit PASS");
            return 0;
        }
        std::puts("v2-test-decode: no test selected");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "v2-test-decode FAIL: %s\n", error.what());
        return 1;
    }
}
