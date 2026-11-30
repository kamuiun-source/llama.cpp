#pragma once

#include <cstddef>

struct ggml_tensor;

namespace ggml_hip_dense_q4_k_repack {

inline constexpr char budget_env[] = "GGML_HIP_GFX906_DENSE_REPACK_MIB";
inline constexpr char prepare_proc[] = "ggml_backend_hip_prepare_dense_q4_k_repack";

using prepare_t = size_t (*)(const ggml_tensor *, size_t);

} // namespace ggml_hip_dense_q4_k_repack
