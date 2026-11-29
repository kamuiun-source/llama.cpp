#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace llama_hip_prefill_width {
constexpr int lane_chunk = 512;

inline bool supported(uint32_t width) {
    return width == 512 || width == 1024 || width == 2048 || width == 3072;
}

inline int parse(std::string_view value) {
    if (value == "512")  { return 512; }
    if (value == "1024") { return 1024; }
    if (value == "2048") { return 2048; }
    if (value == "3072") { return 3072; }
    return 0;
}

inline int startup_capacity() {
    const char * value = std::getenv("LLAMA_EXPERT_HIP_PREFILL_CAPACITY");
    if (!value) {
        return lane_chunk;
    }
    const int capacity = parse(value);
    if (!capacity) {
        throw std::runtime_error("LLAMA_EXPERT_HIP_PREFILL_CAPACITY must be 512, 1024, 2048 or 3072");
    }
    return capacity;
}

template<typename Ranges, typename Execute>
void execute_chunks(const Ranges & by_expert, const std::vector<int32_t> & experts, Execute execute) {
    std::vector<int32_t> lanes;
    for (const auto expert : experts) {
        const auto & group = by_expert[expert];
        if (!lanes.empty() && lanes.size() + group.size() > lane_chunk) {
            execute(lanes);
            lanes.clear();
        }
        auto begin = group.begin();
        while (group.end() - begin > lane_chunk) {
            lanes.assign(begin, begin + lane_chunk);
            execute(lanes);
            lanes.clear();
            begin += lane_chunk;
        }
        lanes.insert(lanes.end(), begin, group.end());
    }
    if (!lanes.empty()) {
        execute(lanes);
    }
}
}
