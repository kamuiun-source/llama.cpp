#pragma once

#include "dense-q4-k-repack-runtime.cuh"

namespace dense_q5_k_repack {

using namespace dense_q4_k_repack;

struct payload_block {
    int2 low[lanes_per_block];
    int2 high[QI8_1 / 2];
};

static_assert(QR5_K == QR4_K && QI5_K / VDR_Q5_K_Q8_1_MMVQ == lanes_per_block);
static_assert(sizeof(payload_block) + sizeof(expanded_metadata) == sizeof(block_q5_K) + 4);

static expanded_metadata * metadata_at(void * packed, size_t count) {
    return reinterpret_cast<expanded_metadata *>(static_cast<payload_block *>(packed) + count);
}

static __global__ void prepare_kernel(const block_q5_K * original, payload_block * payload, expanded_metadata * metadata, int count) {
    const unsigned lane = threadIdx.x % lanes_per_block;
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) / lanes_per_block;
    if (index >= count) {
        return;
    }
    const auto & block = original[index];
    const unsigned pair = lane / (QI8_1 / 2);
    const unsigned word = lane % (QI8_1 / 2);
    const auto * qs = reinterpret_cast<const int *>(block.qs) + pair * QI8_1 + word;
    payload[index].low[lane] = make_int2(qs[0], qs[QI8_1 / 2]);
    if (lane < QI8_1 / 2) {
        const auto * qh = reinterpret_cast<const int *>(block.qh) + lane;
        payload[index].high[lane] = make_int2(qh[0], qh[QI8_1 / 2]);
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
        static_cast<const block_q5_K *>(weight->data), static_cast<payload_block *>(packed), metadata_at(packed, count), count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

struct swiglu_weight {
    const payload_block * payload;
    const expanded_metadata * metadata;

    __device__ __forceinline__ float eval(const block_q8_1 * input, int index, int lane) const {
        const int pair = lane / (QI8_1 / 2);
        const int word = lane % (QI8_1 / 2);
        const int shift = QR5_K * pair;
        const int2 lo = payload[index].low[lane];
        const int2 hi = payload[index].high[word];
        const int vl[2] = {lo.x, lo.y};
        const int vh[2] = {hi.x >> shift, hi.y >> shift};
        const auto & meta = metadata[index];
        const uint32_t scale_min = meta.pairs[pair];
        const auto * scales = reinterpret_cast<const uint8_t *>(&scale_min);
        int u[2 * QR5_K];
        float d8[QR5_K];
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const auto & activation = input[shift + i];
            const auto * q8 = reinterpret_cast<const int *>(activation.qs) + word;
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[QI8_1 / 2];
            d8[i] = __low2float(activation.ds);
        }
        return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, scales, scales + QR5_K, meta.dm, d8);
    }
};

static void launch_swiglu(void * up, void * gate, const ggml_tensor * weight, const void * activation,
                          float * dst, cudaStream_t stream) {
    const size_t count = ggml_nelements(weight) / QK_K;
    project_swiglu<swiglu_weight><<<weight->ne[1], wave_size, 0, stream>>>(
        {static_cast<const payload_block *>(up), metadata_at(up, count)},
        {static_cast<const payload_block *>(gate), metadata_at(gate, count)},
        static_cast<const block_q8_1 *>(activation), dst, weight->ne[0] / QK_K);
}

} // namespace dense_q5_k_repack
