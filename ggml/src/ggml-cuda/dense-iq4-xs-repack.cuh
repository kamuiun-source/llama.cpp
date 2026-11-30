#pragma once

#include "dense-q4-k-repack-runtime.cuh"

namespace dense_iq4_xs_repack {

constexpr int lanes_per_quant = QI4_XS / VDR_IQ4_XS_Q8_1_MMVQ;

struct metadata {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[QK_K / 64];
};

constexpr size_t packed_block_size = lanes_per_quant * sizeof(int4) + sizeof(metadata);
static_assert(packed_block_size == sizeof(block_iq4_xs));

static metadata * metadata_at(void * packed, size_t count) {
    return reinterpret_cast<metadata *>(static_cast<int4 *>(packed) + count * lanes_per_quant);
}

static __global__ void prepare_kernel(const block_iq4_xs * original, int4 * payload, metadata * scales, int count) {
    const unsigned lane = threadIdx.x % lanes_per_quant;
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) / lanes_per_quant;
    if (index >= count) {
        return;
    }

    const auto & block = original[index];
    const auto * qs = reinterpret_cast<const int *>(block.qs) + lane * VDR_IQ4_XS_Q8_1_MMVQ;
    payload[index * lanes_per_quant + lane] = make_int4(qs[0], qs[1], qs[2], qs[3]);
    if (lane == 0) {
        scales[index].d = block.d;
        scales[index].scales_h = block.scales_h;
#pragma unroll
        for (int j = 0; j < QK_K / 64; ++j) {
            scales[index].scales_l[j] = block.scales_l[j];
        }
    }
}

static void prepare(void * packed, const ggml_tensor * weight, cudaStream_t stream) {
    constexpr int threads = 256;
    const int count = ggml_nelements(weight) / QK_K;
    const int groups = (int64_t(count) * lanes_per_quant + threads - 1) / threads;
    prepare_kernel<<<groups, threads, 0, stream>>>(
        static_cast<const block_iq4_xs *>(weight->data), static_cast<int4 *>(packed), metadata_at(packed, count), count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

struct swiglu_weight {
    const int4 * payload;
    const metadata * scales;

    __device__ __forceinline__ float eval(const block_q8_1 * input, int index, int lane) const {
        const int4 codes = payload[index * lanes_per_quant + lane];
        const int words[4] = {codes.x, codes.y, codes.z, codes.w};
        const auto & activation = input[lane];
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = get_int_from_table_16(words[j], kvalues_iq4nl);
            const int u0 = get_int_b4(activation.qs, j);
            const int u1 = get_int_b4(activation.qs, j + 4);
            sumi = ggml_cuda_dp4a(v.x, u0, sumi);
            sumi = ggml_cuda_dp4a(v.y, u1, sumi);
        }
        const auto & scale = scales[index];
        const int ls = ((scale.scales_l[lane / 2] >> (4 * (lane & 1))) & 0x0F) | (((scale.scales_h >> (2 * lane)) & 0x03) << 4);
        sumi *= ls - 32;

        const float d = __half2float(scale.d) * __low2float(activation.ds);
        return d * sumi;
    }
};

static void launch_swiglu(void * up, void * gate, const ggml_tensor * weight, const void * activation,
                          float * dst, cudaStream_t stream) {
    const size_t count = ggml_nelements(weight) / QK_K;
    dense_q4_k_repack::project_swiglu<swiglu_weight, lanes_per_quant><<<weight->ne[1], dense_q4_k_repack::wave_size, 0, stream>>>(
        {static_cast<const int4 *>(up), metadata_at(up, count)},
        {static_cast<const int4 *>(gate), metadata_at(gate, count)},
        static_cast<const block_q8_1 *>(activation), dst, weight->ne[0] / QK_K);
}

} // namespace dense_iq4_xs_repack
