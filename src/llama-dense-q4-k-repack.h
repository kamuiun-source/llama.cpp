#pragma once

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "../ggml/src/ggml-hip-dense-q4-k-repack.h"

#include <charconv>
#include <cstdlib>
#include <cstring>
#include <limits>

inline void llama_prepare_dense_q4_k_repack(const llama_model & model) {
    namespace repack = ggml_hip_dense_q4_k_repack;
    const char * budget_env = std::getenv(repack::budget_env);
    if (!budget_env || !*budget_env) {
        return;
    }

    constexpr size_t mib = 1024 * 1024;
    size_t budget_mib = 0;
    const char * end = budget_env + std::strlen(budget_env);
    const auto result = std::from_chars(budget_env, end, budget_mib);
    if (result.ec != std::errc{} || result.ptr != end || budget_mib > std::numeric_limits<size_t>::max() / mib) {
        LLAMA_LOG_WARN("%s: invalid %s\n", __func__, repack::budget_env);
        return;
    }
    if (budget_mib == 0) {
        return;
    }

    const auto reg = ggml_backend_reg_by_name("ROCm");
    auto prepare = reg ? reinterpret_cast<repack::prepare_t>(ggml_backend_reg_get_proc_address(reg, repack::prepare_proc)) : nullptr;
    if (!prepare) {
        return;
    }

    size_t prepared_bytes = 0;
    unsigned prepared_tensors = 0;
    unsigned q4_k_tensors = 0;
    for (uint32_t i = 0; i < model.hparams.n_layer(); ++i) {
        const auto * weight = model.layers[i].ffn_down;
        if (weight && weight->type == GGML_TYPE_Q4_K) {
            ++q4_k_tensors;
            const size_t bytes = prepare(weight, budget_mib * mib - prepared_bytes);
            prepared_bytes += bytes;
            prepared_tensors += bytes != 0;
        }
    }
    LLAMA_LOG_INFO("HIP gfx906 dense Q4_K repack: prepared %u/%u FFN down tensors, %zu bytes (budget %zu MiB)\n",
                   prepared_tensors, q4_k_tensors, prepared_bytes, budget_mib);
}
