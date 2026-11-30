#pragma once

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "../ggml/src/ggml-hip-dense-q4-k-repack.h"

#include <charconv>
#include <cstdlib>
#include <cstring>
#include <limits>

inline constexpr size_t llama_dense_q4_k_repack_mib = 1024 * 1024;

inline size_t llama_dense_q4_k_repack_budget_mib(const char * name) {
    const char * budget_env = std::getenv(name);
    if (!budget_env || !*budget_env) {
        return 0;
    }

    size_t budget_mib = 0;
    const char * end = budget_env + std::strlen(budget_env);
    const auto result = std::from_chars(budget_env, end, budget_mib);
    if (result.ec != std::errc{} || result.ptr != end || budget_mib > std::numeric_limits<size_t>::max() / llama_dense_q4_k_repack_mib) {
        LLAMA_LOG_WARN("%s: invalid %s\n", __func__, name);
        return 0;
    }
    return budget_mib;
}

inline void llama_prepare_dense_q4_k_repack(const llama_model & model) {
    namespace repack = ggml_hip_dense_q4_k_repack;
    const size_t budget_mib = llama_dense_q4_k_repack_budget_mib(repack::budget_env);
    const size_t gate_up_budget_mib = llama_dense_q4_k_repack_budget_mib(repack::gate_up_budget_env);
    const size_t q5_k_budget_mib = llama_dense_q4_k_repack_budget_mib(repack::q5_k_gate_up_budget_env);
    const size_t iq4_xs_budget_mib = llama_dense_q4_k_repack_budget_mib(repack::iq4_xs_gate_up_budget_env);
    if (budget_mib == 0 && gate_up_budget_mib == 0 && q5_k_budget_mib == 0 && iq4_xs_budget_mib == 0) {
        return;
    }

    const auto reg = ggml_backend_reg_by_name("ROCm");
    if (!reg) {
        return;
    }

    const auto prepare = budget_mib ? reinterpret_cast<repack::prepare_t>(
        ggml_backend_reg_get_proc_address(reg, repack::prepare_proc)) : nullptr;
    const auto prepare_gate_up = (gate_up_budget_mib || q5_k_budget_mib || iq4_xs_budget_mib) ? reinterpret_cast<repack::prepare_gate_up_t>(
        ggml_backend_reg_get_proc_address(reg, repack::prepare_gate_up_proc)) : nullptr;

    size_t prepared_bytes = 0;
    unsigned prepared_tensors = 0;
    unsigned q4_k_tensors = 0;
    struct gate_up_preparation {
        size_t budget_mib;
        size_t prepared_bytes = 0;
        unsigned prepared_pairs = 0;
        unsigned pairs = 0;
    };
    gate_up_preparation gate_up_q4 = {gate_up_budget_mib};
    gate_up_preparation gate_up_q5 = {q5_k_budget_mib};
    gate_up_preparation gate_up_iq4 = {iq4_xs_budget_mib};
    for (uint32_t i = 0; i < model.hparams.n_layer(); ++i) {
        const auto & layer = model.layers[i];
        const auto * down = layer.ffn_down;
        if (prepare && down && down->type == GGML_TYPE_Q4_K) {
            ++q4_k_tensors;
            const size_t bytes = prepare(down, budget_mib * llama_dense_q4_k_repack_mib - prepared_bytes);
            prepared_bytes += bytes;
            prepared_tensors += bytes != 0;
        }
        const auto * up = layer.ffn_up;
        const auto * gate = layer.ffn_gate;
        if (prepare_gate_up && up && gate && up->type == gate->type) {
            gate_up_preparation * pair;
            switch (up->type) {
                case GGML_TYPE_Q4_K: pair = &gate_up_q4; break;
                case GGML_TYPE_Q5_K: pair = &gate_up_q5; break;
                case GGML_TYPE_IQ4_XS: pair = &gate_up_iq4; break;
                default: pair = nullptr; break;
            }
            if (pair && pair->budget_mib) {
                ++pair->pairs;
                const size_t bytes = prepare_gate_up(up, gate, pair->budget_mib * llama_dense_q4_k_repack_mib - pair->prepared_bytes);
                pair->prepared_bytes += bytes;
                pair->prepared_pairs += bytes != 0;
            }
        }
    }
    if (prepare) {
        LLAMA_LOG_INFO("HIP gfx906 dense Q4_K repack: prepared %u/%u FFN down tensors, %zu bytes (budget %zu MiB)\n",
                       prepared_tensors, q4_k_tensors, prepared_bytes, budget_mib);
    }
    const auto log_pairs = [](const char * type, const gate_up_preparation & pair) {
        if (pair.budget_mib) {
            LLAMA_LOG_INFO("HIP gfx906 dense %s repack: prepared %u/%u FFN gate/up pairs, %zu bytes (budget %zu MiB)\n",
                           type, pair.prepared_pairs, pair.pairs, pair.prepared_bytes, pair.budget_mib);
        }
    };
    if (prepare_gate_up) {
        log_pairs("Q4_K", gate_up_q4);
        log_pairs("Q5_K", gate_up_q5);
        log_pairs("IQ4_XS", gate_up_iq4);
    }
}
