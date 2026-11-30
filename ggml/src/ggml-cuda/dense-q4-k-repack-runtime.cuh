#pragma once

#include "dense-q4-k-repack.cuh"

#include <climits>

namespace dense_q4_k_repack {

static bool eligible_weight(const ggml_tensor * weight) {
    return weight->op == GGML_OP_NONE && !(weight->flags & GGML_TENSOR_FLAG_PARAM) && !weight->view_src &&
           weight->data && weight->buffer && ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           ggml_is_matrix(weight) && ggml_is_contiguous(weight) &&
           weight->ne[0] >= QK_K * wave_size * waves_per_row / lanes_per_block && weight->ne[0] % QK_K == 0 &&
           weight->ne[0] <= INT_MAX && weight->ne[1] > 0 && ggml_nelements(weight) / QK_K <= INT_MAX / lanes_per_block;
}

static expanded_metadata * expanded_metadata_at(void * packed, size_t count) {
    return reinterpret_cast<expanded_metadata *>(static_cast<int2 *>(packed) + count * lanes_per_block);
}

static __device__ __forceinline__ uint32_t expand_scale_min_pair(const uint8_t * q, unsigned pair) {
    uint32_t scale_min = 0;
#pragma unroll
    for (unsigned i = 0; i < QR4_K; ++i) {
        const unsigned j = pair * QR4_K + i;
        const uint32_t scale = j < 4 ? q[j] & 63 : (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        const uint32_t min = j < 4 ? q[j + 4] & 63 : (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        scale_min |= (scale | (min << 16)) << (8 * i);
    }
    return scale_min;
}

static __global__ void prepare_kernel(const block_q4_K * original, int2 * payload, expanded_metadata * metadata, int count) {
    const unsigned lane = threadIdx.x % lanes_per_block;
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) / lanes_per_block;
    if (index >= count) {
        return;
    }

    const auto & block = original[index];
    const unsigned pair = lane / (QI8_1 / 2);
    const unsigned word = lane % (QI8_1 / 2);
    const auto * qs = reinterpret_cast<const int *>(block.qs) + pair * QI8_1 + word;
    payload[index * lanes_per_block + lane] = make_int2(qs[0], qs[QI8_1 / 2]);

    if (lane < QR4_K * 2) {
        metadata[index].pairs[lane] = expand_scale_min_pair(block.scales, lane);
    }
    if (lane == 0) {
        metadata[index].dm = block.dm;
    }
}

static void prepare(void * packed, const ggml_tensor * weight, cudaStream_t stream) {
    constexpr int threads = 256;
    const int count = ggml_nelements(weight) / QK_K;
    const int groups = (int64_t(count) * lanes_per_block + threads - 1) / threads;
    prepare_kernel<<<groups, threads, 0, stream>>>(
        static_cast<const block_q4_K *>(weight->data), static_cast<int2 *>(packed), expanded_metadata_at(packed, count), count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

static void launch(void * packed, const ggml_tensor * weight, const void * activation, float * dst,
                   cudaStream_t stream, const float * bias = nullptr) {
    const size_t count = ggml_nelements(weight) / QK_K;
    const auto * metadata = expanded_metadata_at(packed, count);
    const auto * input = static_cast<const block_q8_1 *>(activation);
    const int blocks_per_row = weight->ne[0] / QK_K;
    if (bias) {
        project_one_wave<true, true><<<weight->ne[1], wave_size, 0, stream>>>(packed, metadata, input, dst, blocks_per_row, bias);
    } else {
        project_one_wave<true><<<weight->ne[1], wave_size, 0, stream>>>(packed, metadata, input, dst, blocks_per_row);
    }
}

static void launch_swiglu(void * up, void * gate, const ggml_tensor * weight, const void * activation,
                          float * dst, cudaStream_t stream) {
    const size_t count = ggml_nelements(weight) / QK_K;
    project_swiglu<swiglu_weight><<<weight->ne[1], wave_size, 0, stream>>>(
        {up, expanded_metadata_at(up, count)}, {gate, expanded_metadata_at(gate, count)},
        static_cast<const block_q8_1 *>(activation), dst, weight->ne[0] / QK_K);
}

} // namespace dense_q4_k_repack
