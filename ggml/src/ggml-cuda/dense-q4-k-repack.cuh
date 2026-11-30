#pragma once

#include "unary.cuh"
#include "vecdotq.cuh"

#include <type_traits>

namespace dense_q4_k_repack {

constexpr int lanes_per_block = QI4_K / VDR_Q4_K_Q8_1_MMVQ;
constexpr int wave_size = 64;
constexpr int waves_per_row = 2;

struct packed_metadata {
    half2 dm;
    uint16_t scales[K_SCALE_SIZE / sizeof(uint16_t)];
};

struct expanded_metadata {
    half2 dm;
    uint32_t pairs[QR4_K * 2];
};

static_assert(sizeof(packed_metadata) + lanes_per_block * sizeof(int2) == sizeof(block_q4_K));
static_assert(sizeof(expanded_metadata) == sizeof(packed_metadata) + 4);

template <typename Metadata>
static __device__ __forceinline__ float dot(const int2 * __restrict__ payload, const Metadata & meta,
                                           const block_q8_1 * __restrict__ activation_pair, int lane) {
    const int pair = lane / (QI8_1 / 2);
    const int q8_word = lane % (QI8_1 / 2);
    const int2 weights = payload[lane];
    const int v[2] = {weights.x, weights.y};
    uint16_t scales_and_mins[2];
    if constexpr (std::is_same_v<Metadata, packed_metadata>) {
        const int j = pair & 1;
        const uint32_t s0 = meta.scales[j];
        const uint32_t s2 = meta.scales[j + 2];
        const uint32_t s4 = meta.scales[j + 4];
        const uint32_t high = -uint32_t(pair >= 2);
        scales_and_mins[0] = ((s0 & 0x3f3f) & ~high) | (((s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & high);
        scales_and_mins[1] = ((s2 & 0x3f3f) & ~high) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & high);
    } else {
        const uint32_t scale_min = meta.pairs[pair];
        scales_and_mins[0] = scale_min;
        scales_and_mins[1] = scale_min >> 16;
    }

    const auto * scales = reinterpret_cast<const uint8_t *>(scales_and_mins);
    int u[2 * QR4_K];
    float d8[QR4_K];
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const auto & activation = activation_pair[QR4_K * pair + i];
        const auto * q8 = reinterpret_cast<const int *>(activation.qs) + q8_word;
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[QI8_1 / 2];
        d8[i] = __low2float(activation.ds);
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, scales, scales + QR4_K, meta.dm, d8);
}

template <typename Metadata>
__launch_bounds__(wave_size * waves_per_row, 1)
static __global__ void project(const int2 * __restrict__ payload, const Metadata * __restrict__ metadata,
                               const block_q8_1 * __restrict__ input, float * __restrict__ output, int blocks_per_row) {
    const int tid = wave_size * threadIdx.y + threadIdx.x;
    const int lane = tid % lanes_per_block;
    const int row_start = blockIdx.x * blocks_per_row;

    float sum = 0.0f;
    for (int k = tid / lanes_per_block; k < blocks_per_row; k += wave_size * waves_per_row / lanes_per_block) {
        const int index = row_start + k;
        sum += dot(payload + index * lanes_per_block, metadata[index], input + k * (QK_K / QK8_1), lane);
    }

    // Match the existing gfx906 single-column MMVQ reduction.
    __shared__ float partial[wave_size];
    if (threadIdx.y == 1) {
        partial[threadIdx.x] = sum;
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        sum = warp_reduce_sum<wave_size>(sum + partial[threadIdx.x]);
        if (threadIdx.x == 0) {
            output[blockIdx.x] = sum;
        }
    }
}

template <bool repacked>
static __device__ __forceinline__ float dot_one_wave(const void * __restrict__ weights,
                                                    const expanded_metadata * __restrict__ metadata,
                                                    const block_q8_1 * __restrict__ activation, int index, int lane) {
    if constexpr (repacked) {
        const auto * payload = static_cast<const int2 *>(weights);
        return dot(payload + index * lanes_per_block, metadata[index], activation, lane);
    } else {
        return vec_dot_q4_K_q8_1(weights, activation, index, VDR_Q4_K_Q8_1_MMVQ * lane);
    }
}

template <bool repacked, bool has_bias = false>
__launch_bounds__(wave_size, 1)
static __global__ void project_one_wave(const void * __restrict__ weights,
                                        const expanded_metadata * __restrict__ metadata,
                                        const block_q8_1 * __restrict__ input, float * __restrict__ output,
                                        int blocks_per_row, const float * bias = nullptr) {
    constexpr int blocks_per_wave = wave_size / lanes_per_block;
    const int lane = threadIdx.x % lanes_per_block;
    const int row_start = blockIdx.x * blocks_per_row;
    float sum_first = 0.0f;
    float sum_second = 0.0f;

    // Keep the original waves' partial sums separate until the reduction.
    for (int k = threadIdx.x / lanes_per_block; k < blocks_per_row; k += 2 * blocks_per_wave) {
        const int index = row_start + k;
        sum_first += dot_one_wave<repacked>(weights, metadata, input + k * (QK_K / QK8_1), index, lane);
        const int k_second = k + blocks_per_wave;
        if (k_second < blocks_per_row) {
            const int index_second = index + blocks_per_wave;
            sum_second += dot_one_wave<repacked>(weights, metadata, input + k_second * (QK_K / QK8_1), index_second, lane);
        }
    }

    const float sum = warp_reduce_sum<wave_size>(sum_first + sum_second);
    if (threadIdx.x == 0) {
        if constexpr (has_bias) {
            output[blockIdx.x] = sum + bias[blockIdx.x];
        } else {
            output[blockIdx.x] = sum;
        }
    }
}

__launch_bounds__(wave_size, 1)
static __global__ void project_swiglu(const void * __restrict__ up,
                                      const expanded_metadata * __restrict__ up_meta,
                                      const void * __restrict__ gate,
                                      const expanded_metadata * __restrict__ gate_meta,
                                      const block_q8_1 * __restrict__ input, float * __restrict__ output,
                                      int blocks_per_row) {
    constexpr int blocks_per_wave = wave_size / lanes_per_block;
    const int lane = threadIdx.x % lanes_per_block;
    const int row_start = blockIdx.x * blocks_per_row;
    float up_first = 0.0f;
    float up_second = 0.0f;
    float gate_first = 0.0f;
    float gate_second = 0.0f;

    // Keep the original waves' partial sums separate for both projections.
    for (int k = threadIdx.x / lanes_per_block; k < blocks_per_row; k += 2 * blocks_per_wave) {
        const int index = row_start + k;
        const auto * activation = input + k * (QK_K / QK8_1);
        up_first += dot_one_wave<true>(up, up_meta, activation, index, lane);
        gate_first += dot_one_wave<true>(gate, gate_meta, activation, index, lane);

        const int k_second = k + blocks_per_wave;
        if (k_second < blocks_per_row) {
            const int index_second = index + blocks_per_wave;
            const auto * activation_second = input + k_second * (QK_K / QK8_1);
            up_second += dot_one_wave<true>(up, up_meta, activation_second, index_second, lane);
            gate_second += dot_one_wave<true>(gate, gate_meta, activation_second, index_second, lane);
        }
    }

    const float up_sum = warp_reduce_sum<wave_size>(up_first + up_second);
    const float gate_sum = warp_reduce_sum<wave_size>(gate_first + gate_second);
    if (threadIdx.x == 0) {
        output[blockIdx.x] = (up_sum + 0.0f) * ggml_cuda_op_silu_single(gate_sum + 0.0f);
    }
}

} // namespace dense_q4_k_repack
