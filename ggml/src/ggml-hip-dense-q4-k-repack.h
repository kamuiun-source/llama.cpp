#pragma once

#include <cstddef>

struct ggml_tensor;

namespace ggml_hip_dense_q4_k_repack {

inline constexpr char budget_env[] = "GGML_HIP_GFX906_DENSE_REPACK_MIB";
inline constexpr char gate_up_budget_env[] = "GGML_HIP_GFX906_DENSE_GATE_UP_REPACK_MIB";
inline constexpr char q5_k_gate_up_budget_env[] = "GGML_HIP_GFX906_DENSE_Q5_K_GATE_UP_REPACK_MIB";
inline constexpr char iq4_xs_gate_up_budget_env[] = "GGML_HIP_GFX906_DENSE_IQ4_XS_GATE_UP_REPACK_MIB";
inline constexpr char prepare_gate_up_proc[] = "ggml_backend_hip_prepare_dense_q4_k_gate_up_repack";
inline constexpr char prepare_proc[] = "ggml_backend_hip_prepare_dense_q4_k_repack";

using prepare_t = size_t (*)(const ggml_tensor *, size_t);
using prepare_gate_up_t = size_t (*)(const ggml_tensor *, const ggml_tensor *, size_t);

} // namespace ggml_hip_dense_q4_k_repack
