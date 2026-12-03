#include "placement.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace ds41 {
namespace {

class PlacementParser {
public:
    explicit PlacementParser(const std::string & text) : text_(text) {}

    PlacementPlan parse() {
        PlacementPlan plan;
        std::array<bool, kLayerCount> seen_layers = {};
        expect('{');
        skip_space();
        if (consume('}')) {
            throw std::runtime_error("placement JSON has no layers");
        }
        while (true) {
            const uint32_t layer = parse_layer_key();
            if (layer >= kLayerCount) {
                throw std::runtime_error("placement layer is out of range");
            }
            if (seen_layers[layer]) {
                throw std::runtime_error("duplicate placement layer");
            }
            seen_layers[layer] = true;
            expect(':');
            auto & ids = plan.hot_order[layer];
            parse_ids(ids);
            skip_space();
            if (consume('}')) {
                break;
            }
            expect(',');
        }
        skip_space();
        if (position_ != text_.size()) {
            throw std::runtime_error("trailing data in placement JSON");
        }
        if (std::find(seen_layers.begin(), seen_layers.end(), false) != seen_layers.end()) {
            throw std::runtime_error("placement JSON is missing layers");
        }
        return plan;
    }

private:
    void skip_space() {
        while (position_ < text_.size()) {
            const char c = text_[position_];
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                break;
            }
            ++position_;
        }
    }

    bool consume(char expected) {
        skip_space();
        if (position_ < text_.size() && text_[position_] == expected) {
            ++position_;
            return true;
        }
        return false;
    }

    void expect(char expected) {
        if (!consume(expected)) {
            throw std::runtime_error(std::string("placement JSON expected '") + expected + "'");
        }
    }

    uint32_t parse_layer_key() {
        expect('"');
        const size_t start = position_;
        while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
            ++position_;
        }
        if (start == position_) {
            throw std::runtime_error("placement layer key is not numeric");
        }
        expect('"');
        uint64_t value = 0;
        for (size_t i = start; i < position_ - 1; ++i) {
            value = value * 10 + static_cast<uint64_t>(text_[i] - '0');
        }
        if (value > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("placement layer key overflows");
        }
        return static_cast<uint32_t>(value);
    }

    uint32_t parse_id() {
        skip_space();
        if (position_ >= text_.size() || text_[position_] < '0' || text_[position_] > '9') {
            throw std::runtime_error("placement expert ID is not numeric");
        }
        uint64_t value = 0;
        while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
            value = value * 10 + static_cast<uint64_t>(text_[position_] - '0');
            if (value > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("placement expert ID overflows");
            }
            ++position_;
        }
        return static_cast<uint32_t>(value);
    }

    void parse_ids(std::vector<uint32_t> & ids) {
        expect('[');
        std::unordered_set<uint32_t> seen;
        skip_space();
        if (consume(']')) {
            return;
        }
        while (true) {
            const uint32_t id = parse_id();
            if (id >= kExpertCount) {
                throw std::runtime_error("placement expert ID is out of range");
            }
            if (!seen.insert(id).second) {
                throw std::runtime_error("duplicate placement expert ID");
            }
            ids.push_back(id);
            skip_space();
            if (consume(']')) {
                break;
            }
            expect(',');
        }
    }

    const std::string & text_;
    size_t position_ = 0;
};

} // namespace

namespace {

// logs/routing_train_mixed.json 用パーサ。構造: { "0": [384 ints], ..., "39": [384 ints] }
// （各レイヤに 384 個のエキスパート頻度カウント）。
class RoutingParser {
public:
    explicit RoutingParser(const std::string & text) : text_(text) {}

    std::array<std::vector<uint32_t>, kLayerCount> parse() {
        std::array<std::vector<uint32_t>, kLayerCount> counts{};
        std::array<bool, kLayerCount> seen_layers = {};
        expect('{');
        skip_space();
        if (consume('}')) {
            throw std::runtime_error("routing JSON has no layers");
        }
        while (true) {
            uint32_t layer = parse_layer_key();
            if (seen_layers[layer]) {
                throw std::runtime_error("duplicate routing layer");
            }
            seen_layers[layer] = true;
            expect(':');
            auto & ids = counts[layer];
            parse_counts(ids);
            skip_space();
            if (consume('}')) {
                break;
            }
            expect(',');
        }
        skip_space();
        if (position_ != text_.size()) {
            throw std::runtime_error("trailing data in routing JSON");
        }
        if (std::find(seen_layers.begin(), seen_layers.end(), false) != seen_layers.end()) {
            throw std::runtime_error("routing JSON is missing layers");
        }
        for (uint32_t layer = 0; layer < kLayerCount; ++layer) {
            if (counts[layer].size() != kExpertCount) {
                throw std::runtime_error("routing layer has wrong expert count");
            }
        }
        return counts;
    }

private:
    void skip_space() {
        while (position_ < text_.size()) {
            const char c = text_[position_];
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') break;
            ++position_;
        }
    }

    bool consume(char expected) {
        skip_space();
        if (position_ < text_.size() && text_[position_] == expected) {
            ++position_;
            return true;
        }
        return false;
    }

    void expect(char expected) {
        if (!consume(expected)) {
            throw std::runtime_error(std::string("routing JSON expected '") + expected + "'");
        }
    }

    uint32_t parse_layer_key() {
        expect('"');
        const size_t start = position_;
        while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
            ++position_;
        }
        if (start == position_) {
            throw std::runtime_error("routing layer key is not numeric");
        }
        expect('"');
        uint64_t value = 0;
        for (size_t i = start; i < position_ - 1; ++i) {
            value = value * 10 + static_cast<uint64_t>(text_[i] - '0');
        }
        if (value >= kLayerCount) {
            throw std::runtime_error("routing layer key is out of range");
        }
        return static_cast<uint32_t>(value);
    }

    uint32_t parse_count() {
        skip_space();
        if (position_ >= text_.size() || text_[position_] < '0' || text_[position_] > '9') {
            throw std::runtime_error("routing expert count is not numeric");
        }
        uint64_t value = 0;
        while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
            value = value * 10 + static_cast<uint64_t>(text_[position_] - '0');
            if (value > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("routing expert count overflows");
            }
            ++position_;
        }
        return static_cast<uint32_t>(value);
    }

    void parse_counts(std::vector<uint32_t> & ids) {
        expect('[');
        skip_space();
        if (consume(']')) {
            return;
        }
        while (true) {
            ids.push_back(parse_count());
            skip_space();
            if (consume(']')) {
                break;
            }
            expect(',');
        }
    }

    const std::string & text_;
    size_t position_ = 0;
};

} // namespace

PlacementPlan load_hot_routing_json(const std::string & path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open routing JSON " + path);
    }
    const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    const auto counts = RoutingParser(text).parse();
    PlacementPlan plan;
    for (uint32_t layer = 0; layer < kLayerCount; ++layer) {
        std::vector<uint32_t> order(kExpertCount);
        for (uint32_t id = 0; id < kExpertCount; ++id) {
            order[id] = id;
        }
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (counts[layer][a] != counts[layer][b]) {
                return counts[layer][a] > counts[layer][b];
            }
            return a < b;
        });
        plan.hot_order[layer] = order;
    }
    return plan;
}

PlacementPlan load_placement_json(const std::string & path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open placement JSON " + path);
    }
    const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    return PlacementParser(text).parse();
}

void assign_placement(PlacementPlan & plan, uint32_t gpu0_count, uint32_t gpu1_count) {
    if (gpu0_count > kExpertCount || gpu1_count > kExpertCount - gpu0_count) {
        throw std::runtime_error("placement counts exceed expert count");
    }
    for (size_t layer = 0; layer < kLayerCount; ++layer) {
        std::vector<uint32_t> order = plan.hot_order[layer];
        std::array<bool, kExpertCount> seen = {};
        for (uint32_t id : order) {
            if (id >= kExpertCount || seen[id]) {
                throw std::runtime_error("invalid hot expert order");
            }
            seen[id] = true;
        }
        for (uint32_t id = 0; id < kExpertCount; ++id) {
            if (!seen[id]) {
                order.push_back(id);
            }
        }
        plan.gpu0[layer].assign(order.begin(), order.begin() + gpu0_count);
        plan.gpu1[layer].assign(order.begin() + gpu0_count, order.begin() + gpu0_count + gpu1_count);
    }
}

void assign_placement_round_robin(PlacementPlan & plan, uint32_t gpu0_count, uint32_t gpu1_count) {
    if (gpu0_count > kExpertCount || gpu1_count > kExpertCount - gpu0_count) {
        throw std::runtime_error("placement counts exceed expert count");
    }
    for (size_t layer = 0; layer < kLayerCount; ++layer) {
        std::vector<uint32_t> order = plan.hot_order[layer];
        std::array<bool, kExpertCount> seen = {};
        for (uint32_t id : order) {
            if (id >= kExpertCount || seen[id]) {
                throw std::runtime_error("invalid hot expert order");
            }
            seen[id] = true;
        }
        for (uint32_t id = 0; id < kExpertCount; ++id) {
            if (!seen[id]) {
                order.push_back(id);
            }
        }
        std::vector<uint32_t> & gpu0 = plan.gpu0[layer];
        std::vector<uint32_t> & gpu1 = plan.gpu1[layer];
        const uint32_t caps[2] = {gpu0_count, gpu1_count};
        std::vector<uint32_t> * vecs[2] = {&gpu0, &gpu1};
        gpu0.clear();
        gpu1.clear();
        for (size_t rank = 0; rank < order.size(); ++rank) {
            const uint32_t primary = (rank % 2 == 0) ? 0u : 1u;
            if (vecs[primary]->size() < caps[primary]) {
                vecs[primary]->push_back(order[rank]);
                continue;
            }
            const uint32_t other = 1u - primary;
            if (vecs[other]->size() < caps[other]) {
                vecs[other]->push_back(order[rank]);
            }
        }
    }
}

CapacityResult compute_capacities(const CapacityInput & input) {
    if (input.expert_bytes == 0) {
        throw std::runtime_error("expert byte size must be nonzero");
    }
    CapacityResult result;
    for (size_t rank = 0; rank < 2; ++rank) {
        size_t usable = 0;
        if (input.free_bytes[rank] >= input.reserve_bytes[rank]) {
            usable = input.free_bytes[rank] - input.reserve_bytes[rank];
            // fixed_bytes は free_bytes 取得前に確保済みの分、mirror_bytes は
            // 取得後に別領域へ確保する分。両方を予約してからエキスパート数を求める。
            const size_t accounted = input.fixed_bytes[rank] >
                                     std::numeric_limits<size_t>::max() -
                                         input.mirror_bytes[rank]
                ? std::numeric_limits<size_t>::max()
                : input.fixed_bytes[rank] + input.mirror_bytes[rank];
            if (usable >= accounted) {
                usable -= accounted;
            } else {
                usable = 0;
            }
        }
        result.counts[rank] = static_cast<uint32_t>(std::min<size_t>(
            kExpertCount, usable / input.expert_bytes));
    }
    result.counts[1] = std::min(result.counts[1], kExpertCount - result.counts[0]);
    return result;
}

} // namespace ds41
