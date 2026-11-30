#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "ggml-cuda/dense-q4-k-repack-runtime.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/quantize.cuh"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

using namespace dense_q4_k_repack;

template <typename T>
static T * upload(const std::vector<T> & src) {
    T * dst = nullptr;
    CUDA_CHECK(hipMalloc(&dst, src.size() * sizeof(T)));
    CUDA_CHECK(hipMemcpy(dst, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice));
    return dst;
}

static void repack(const block_q4_K & src, int2 * payload, packed_metadata & packed, expanded_metadata & expanded) {
    std::memcpy(&packed.dm, &src.dm, sizeof(src.dm));
    std::memcpy(&expanded.dm, &src.dm, sizeof(src.dm));
    std::memcpy(packed.scales, src.scales, sizeof(src.scales));

    for (int lane = 0; lane < lanes_per_block; ++lane) {
        const int word = lane % (QI8_1 / 2);
        const int pair = lane / (QI8_1 / 2);
        const uint8_t * qs = src.qs + (pair * QK8_1 + word * sizeof(int));
        std::memcpy(&payload[lane].x, qs, sizeof(int));
        std::memcpy(&payload[lane].y, qs + QK8_1 / 2, sizeof(int));
    }

    for (int j = 0; j < QK_K / QK8_1; ++j) {
        // GGML Q4_K packs the upper four scales and minima across three byte groups.
        const auto * q = src.scales;
        const uint32_t scale = j < 4 ? q[j] & 63 : (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        const uint32_t min = j < 4 ? q[j + 4] & 63 : (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        const int byte_shift = 8 * (j % 2);
        expanded.pairs[j / 2] |= (scale | (min << 16)) << byte_shift;
    }
}

static void compare(const char * label, const std::vector<float> & reference, const std::vector<float> & result,
                    bool & all_equal) {
    size_t unequal = 0;
    size_t nonfinite = 0;
    double max_abs = 0.0;
    double squared = 0.0;
    for (size_t i = 0; i < reference.size(); ++i) {
        unequal += std::memcmp(&reference[i], &result[i], sizeof(float)) != 0;
        if (std::isfinite(reference[i]) && std::isfinite(result[i])) {
            const double abs = std::abs(double(result[i]) - double(reference[i]));
            max_abs = std::max(max_abs, abs);
            squared += abs * abs;
        } else {
            ++nonfinite;
        }
    }
    std::printf("%s bit_different=%zu/%zu nonfinite=%zu max_abs=%.9g rmse=%.9g\n",
                label, unequal, result.size(), nonfinite, max_abs, std::sqrt(squared / result.size()));
    all_equal &= unequal == 0 && nonfinite == 0;
}

static bool read_weights(FILE * file, const gguf_context * model, int64_t index, std::vector<block_q4_K> & weights) {
    const size_t data_offset = gguf_get_data_offset(model);
    const size_t tensor_offset = gguf_get_tensor_offset(model, index);
    constexpr auto max_file_offset = std::numeric_limits<off_t>::max();
    return data_offset <= size_t(max_file_offset) && tensor_offset <= size_t(max_file_offset) - data_offset &&
           gguf_get_tensor_size(model, index) == weights.size() * sizeof(block_q4_K) &&
           fseeko(file, off_t(data_offset + tensor_offset), SEEK_SET) == 0 &&
           std::fread(weights.data(), sizeof(block_q4_K), weights.size(), file) == weights.size();
}

template <typename Launch>
static void measure_swiglu(hipStream_t stream, int iterations, const Launch & launch) {
    constexpr std::array labels = {"mmvq_swiglu", "repack_148b_one_wave_swiglu"};
    std::array<hipGraphExec_t, labels.size()> graphs;
    for (size_t variant = 0; variant < labels.size(); ++variant) {
        hipGraph_t graph;
        CUDA_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        for (int i = 0; i < iterations; ++i) {
            launch(variant);
        }
        CUDA_CHECK(hipStreamEndCapture(stream, &graph));
        CUDA_CHECK(hipGraphInstantiate(&graphs[variant], graph, nullptr, nullptr, 0));
        CUDA_CHECK(hipGraphDestroy(graph));
        CUDA_CHECK(hipGraphLaunch(graphs[variant], stream));
        CUDA_CHECK(hipStreamSynchronize(stream));
    }

    hipEvent_t start, stop;
    CUDA_CHECK(hipEventCreate(&start));
    CUDA_CHECK(hipEventCreate(&stop));
    for (int round = 0; round < 4; ++round) {
        for (size_t position = 0; position < labels.size(); ++position) {
            const size_t variant = round % 2 == 0 ? position : labels.size() - 1 - position;
            CUDA_CHECK(hipEventRecord(start, stream));
            CUDA_CHECK(hipGraphLaunch(graphs[variant], stream));
            CUDA_CHECK(hipEventRecord(stop, stream));
            CUDA_CHECK(hipEventSynchronize(stop));
            float ms = 0.0f;
            CUDA_CHECK(hipEventElapsedTime(&ms, start, stop));
            std::printf("round=%d %s with_quantize_us=%.3f\n", round + 1, labels[variant], 1000.0 * ms / iterations);
        }
    }
    CUDA_CHECK(hipEventDestroy(start));
    CUDA_CHECK(hipEventDestroy(stop));
    for (const auto graph : graphs) {
        CUDA_CHECK(hipGraphExecDestroy(graph));
    }
}

int main(int argc, char ** argv) {
    char * end = nullptr;
    const long iterations_arg = argc >= 4 ? std::strtol(argv[3], &end, 10) : 200;
    if (argc < 2 || argc > 5 || (end && *end != '\0') || iterations_arg < 1 || iterations_arg > 10000) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [TENSOR=blk.6.ffn_gate.weight] [ITERATIONS=200] [GATE_TENSOR]\n", argv[0]);
        return 1;
    }

    const int iterations = iterations_arg;
    const char * name = argc > 2 ? argv[2] : "blk.6.ffn_gate.weight";
    const std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(argv[1], "rb"), std::fclose);
    if (!file) {
        std::perror(argv[1]);
        return 1;
    }

    ggml_context * ggml_raw = nullptr;
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> model(
        gguf_init_from_file_ptr(file.get(), {true, &ggml_raw}), gguf_free);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ggml(ggml_raw, ggml_free);
    if (!model || !ggml) {
        return 1;
    }

    const auto index = gguf_find_tensor(model.get(), name);
    const auto * tensor = ggml_get_tensor(ggml.get(), name);
    if (index < 0 || !tensor || tensor->type != GGML_TYPE_Q4_K || ggml_n_dims(tensor) != 2 ||
        tensor->ne[0] < QK_K * wave_size * waves_per_row / lanes_per_block ||
        tensor->ne[0] > INT32_MAX || tensor->ne[1] > INT32_MAX ||
        tensor->ne[0] % QK_K != 0 || ggml_nelements(tensor) / QK_K > INT32_MAX / lanes_per_block) {
        std::fprintf(stderr, "%s must be a supported Q4_K matrix with K >= 2048\n", name);
        return 1;
    }

    const int64_t columns = tensor->ne[0];
    const int64_t rows = tensor->ne[1];
    const int blocks_per_row = columns / QK_K;
    const size_t count = rows * blocks_per_row;
    std::vector<block_q4_K> weights(count);
    if (!read_weights(file.get(), model.get(), index, weights)) {
        std::fprintf(stderr, "could not read %s from %s\n", name, argv[1]);
        return 1;
    }

    const char * gate_name = argc == 5 ? argv[4] : nullptr;
    const auto * gate_tensor = gate_name ? ggml_get_tensor(ggml.get(), gate_name) : nullptr;
    std::vector<block_q4_K> gate_weights;
    if (gate_name) {
        const auto gate_index = gguf_find_tensor(model.get(), gate_name);
        if (gate_index < 0 || !gate_tensor || gate_tensor->type != GGML_TYPE_Q4_K || !ggml_are_same_shape(tensor, gate_tensor)) {
            std::fprintf(stderr, "%s must be a Q4_K matrix matching %s\n", gate_name, name);
            return 1;
        }
        gate_weights.resize(count);
        if (!read_weights(file.get(), model.get(), gate_index, gate_weights)) {
            std::fprintf(stderr, "could not read %s from %s\n", gate_name, argv[1]);
            return 1;
        }
    }

    std::vector<int2> payload(count * lanes_per_block);
    std::vector<packed_metadata> packed_metadata_host(count);
    std::vector<expanded_metadata> expanded_metadata_host(count);
    const auto repack_start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < count; ++i) {
        repack(weights[i], payload.data() + i * lanes_per_block, packed_metadata_host[i], expanded_metadata_host[i]);
    }

    const std::chrono::duration<double, std::milli> repack_elapsed = std::chrono::steady_clock::now() - repack_start;
    std::printf("cpu_repack_both_ms=%.3f\n", repack_elapsed.count());

    int device = 0;
    CUDA_CHECK(hipGetDevice(&device));
    hipDeviceProp_t props;
    CUDA_CHECK(hipGetDeviceProperties(&props, device));
    if (std::strncmp(props.gcnArchName, "gfx906", 6) != 0 || props.warpSize != wave_size) {
        std::fprintf(stderr, "select a gfx906 with HIP_VISIBLE_DEVICES (got %s)\n", props.gcnArchName);
        return 1;
    }

    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_cuda_init(device), ggml_backend_free);
    if (!backend) {
        return 1;
    }
    auto & cuda_context = *static_cast<ggml_backend_cuda_context *>(backend->context);

    hipStream_t stream;
    CUDA_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    std::printf("tensor=%s K=%lld rows=%lld device=%s arch=%s iterations=%d\n",
                name, (long long) columns, (long long) rows, props.name, props.gcnArchName, iterations);

    std::vector<float> input(columns);
    uint32_t seed = 1;
    for (float & x : input) {
        seed = 1664525u * seed + 1013904223u;
        x = float(int(seed >> 16) - 32768) / 32768.0f;
    }

    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> weights_buffer(
        ggml_backend_alloc_buffer(backend.get(), count * sizeof(block_q4_K)), ggml_backend_buffer_free);
    if (!weights_buffer) {
        return 1;
    }
    ggml_backend_buffer_set_usage(weights_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto * weights_device = ggml_backend_buffer_get_base(weights_buffer.get());
    CUDA_CHECK(hipMemcpy(weights_device, weights.data(), count * sizeof(block_q4_K), hipMemcpyHostToDevice));
    auto * payload_device = upload(payload);
    auto * packed_device = upload(packed_metadata_host);
    auto * expanded_device = upload(expanded_metadata_host);
    auto * input_device = upload(input);
    const int64_t padded = GGML_PAD(columns, MATRIX_ROW_PADDING);
    block_q8_1 * input_quantized = nullptr;
    CUDA_CHECK(hipMalloc(&input_quantized, padded / QK8_1 * sizeof(block_q8_1)));
    quantize_row_q8_1_cuda(input_device, input_quantized, columns, columns, columns, columns, padded, 1, 1, 1, stream);

    constexpr std::array labels = {"mmvq", "repack_144b", "repack_148b", "repack_148b_one_wave", "q4_k_one_wave"};
    constexpr std::array<size_t, labels.size()> bytes_per_block = {
        sizeof(block_q4_K),
        sizeof(packed_metadata) + lanes_per_block * sizeof(int2),
        sizeof(expanded_metadata) + lanes_per_block * sizeof(int2),
        sizeof(expanded_metadata) + lanes_per_block * sizeof(int2),
        sizeof(block_q4_K),
    };
    std::array<float *, labels.size()> outputs;
    std::array<hipGraphExec_t, labels.size()> execs;
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ops(
        ggml_init({2 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!ops) {
        return 1;
    }
    auto * input_tensor = ggml_new_tensor_1d(ops.get(), GGML_TYPE_F32, columns);
    auto * output_tensor = ggml_new_tensor_1d(ops.get(), GGML_TYPE_F32, rows);
    if (!input_tensor || !output_tensor) {
        return 1;
    }
    for (size_t variant = 0; variant < labels.size(); ++variant) {
        std::printf("%s resident_weight_bytes=%zu\n", labels[variant], count * bytes_per_block[variant]);
    }

    const auto launch = [&](size_t variant) {
        switch (variant) {
            case 0:
                ggml_cuda_op_mul_mat_vec_q(cuda_context, tensor, input_tensor, output_tensor,
                    reinterpret_cast<const char *>(weights_device), input_device,
                    reinterpret_cast<const char *>(input_quantized), outputs[variant], 0, rows, 1, padded, stream);
                break;
            case 1:
                project<<<rows, dim3(wave_size, waves_per_row), 0, stream>>>(
                    payload_device, packed_device, input_quantized, outputs[variant], blocks_per_row);
                break;
            case 2:
                project<<<rows, dim3(wave_size, waves_per_row), 0, stream>>>(
                    payload_device, expanded_device, input_quantized, outputs[variant], blocks_per_row);
                break;
            case 3:
                project_one_wave<true><<<rows, wave_size, 0, stream>>>(
                    payload_device, expanded_device, input_quantized, outputs[variant], blocks_per_row);
                break;
            case 4:
                project_one_wave<false><<<rows, wave_size, 0, stream>>>(
                    weights_device, nullptr, input_quantized, outputs[variant], blocks_per_row);
                break;
        }
    };

    bool all_equal = true;
    std::vector<float> reference(rows);
    std::vector<float> result(rows);
    for (size_t variant = 0; variant < labels.size(); ++variant) {
        CUDA_CHECK(hipMalloc(&outputs[variant], rows * sizeof(float)));
        launch(variant);
        CUDA_CHECK(hipGetLastError());
        auto & values = variant == 0 ? reference : result;
        CUDA_CHECK(hipMemcpyAsync(values.data(), outputs[variant], rows * sizeof(float), hipMemcpyDeviceToHost, stream));
        CUDA_CHECK(hipStreamSynchronize(stream));
        if (variant != 0) {
            compare(labels[variant], reference, result, all_equal);
        }

        hipGraph_t graph;
        CUDA_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        for (int i = 0; i < iterations; ++i) {
            launch(variant);
        }
        CUDA_CHECK(hipStreamEndCapture(stream, &graph));
        CUDA_CHECK(hipGraphInstantiate(&execs[variant], graph, nullptr, nullptr, 0));
        CUDA_CHECK(hipGraphDestroy(graph));
        CUDA_CHECK(hipGraphLaunch(execs[variant], stream));
        CUDA_CHECK(hipStreamSynchronize(stream));
    }

    ggml_tensor production_tensor = *tensor;
    production_tensor.data = weights_device;
    production_tensor.buffer = weights_buffer.get();
    void * production_weights = nullptr;
    CUDA_CHECK(hipMalloc(&production_weights, count * bytes_per_block[3]));
    prepare(production_weights, &production_tensor, stream);
    dense_q4_k_repack::launch(production_weights, &production_tensor, input_quantized, outputs[3], stream);
    CUDA_CHECK(hipGetLastError());
    CUDA_CHECK(hipMemcpyAsync(result.data(), outputs[3], rows * sizeof(float), hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    compare("gpu_pack_148b_one_wave", reference, result, all_equal);
    std::vector<float> residual(rows);
    for (int64_t i = 0; i < rows; ++i) {
        residual[i] = float(i % 251 - 125) / 47.0f;
    }
    auto * residual_device = upload(residual);
    ggml_tensor residual_tensor = *output_tensor;
    residual_tensor.data = residual_device;
    input_tensor->data = input_device;
    output_tensor->data = outputs[0];
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.x_bias = &residual_tensor;
    ggml_cuda_mul_mat_vec_q(cuda_context, &production_tensor, input_tensor, nullptr, output_tensor, &fusion);
    ggml_backend_synchronize(backend.get());
    CUDA_CHECK(hipMemcpy(reference.data(), outputs[0], rows * sizeof(float), hipMemcpyDeviceToHost));

    dense_q4_k_repack::launch(production_weights, &production_tensor, input_quantized, outputs[3], stream, residual_device);
    CUDA_CHECK(hipGetLastError());
    CUDA_CHECK(hipMemcpyAsync(result.data(), outputs[3], rows * sizeof(float), hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    compare("gpu_pack_148b_one_wave_residual", reference, result, all_equal);
    CUDA_CHECK(hipFree(residual_device));
    if (gate_tensor) {
        std::printf("swiglu_pair up=%s gate=%s\n", name, gate_name);
        auto * gate_device = upload(gate_weights);
        ggml_tensor original_gate = *gate_tensor;
        original_gate.data = gate_device;
        void * packed_gate = nullptr;
        CUDA_CHECK(hipMalloc(&packed_gate, count * bytes_per_block[3]));
        prepare(packed_gate, &original_gate, stream);

        ggml_cuda_mm_fusion_args_host swiglu{};
        swiglu.gate = &original_gate;
        swiglu.glu_op = GGML_GLU_OP_SWIGLU;
        ggml_cuda_mul_mat_vec_q(cuda_context, &production_tensor, input_tensor, nullptr, output_tensor, &swiglu);
        ggml_backend_synchronize(backend.get());
        CUDA_CHECK(hipMemcpy(reference.data(), outputs[0], rows * sizeof(float), hipMemcpyDeviceToHost));

        launch_swiglu(production_weights, packed_gate, &production_tensor, input_quantized, outputs[3], stream);
        CUDA_CHECK(hipGetLastError());
        CUDA_CHECK(hipMemcpyAsync(result.data(), outputs[3], rows * sizeof(float), hipMemcpyDeviceToHost, stream));
        CUDA_CHECK(hipStreamSynchronize(stream));
        compare("gpu_pack_148b_one_wave_swiglu", reference, result, all_equal);
        // Both graphs quantize the same activation once per fused launch.
        const hipStream_t fusion_stream = cuda_context.stream();
        measure_swiglu(fusion_stream, iterations, [&](size_t variant) {
            if (variant == 0) {
                ggml_cuda_mul_mat_vec_q(cuda_context, &production_tensor, input_tensor, nullptr, output_tensor, &swiglu);
            } else {
                quantize_row_q8_1_cuda(input_device, input_quantized, columns, columns, columns, columns,
                                      padded, 1, 1, 1, fusion_stream);
                launch_swiglu(production_weights, packed_gate, &production_tensor, input_quantized, outputs[3], fusion_stream);
            }
        });
        CUDA_CHECK(hipFree(packed_gate));
        CUDA_CHECK(hipFree(gate_device));
    }
    CUDA_CHECK(hipFree(production_weights));

    hipEvent_t start, stop;
    CUDA_CHECK(hipEventCreate(&start));
    CUDA_CHECK(hipEventCreate(&stop));
    for (int round = 0; round < 4; ++round) {
        for (size_t position = 0; position < labels.size(); ++position) {
            const size_t variant = round % 2 == 0 ? position : labels.size() - 1 - position;
            CUDA_CHECK(hipEventRecord(start, stream));
            CUDA_CHECK(hipGraphLaunch(execs[variant], stream));
            CUDA_CHECK(hipEventRecord(stop, stream));
            CUDA_CHECK(hipEventSynchronize(stop));
            float ms = 0.0f;
            CUDA_CHECK(hipEventElapsedTime(&ms, start, stop));
            const double us = 1000.0 * ms / iterations;
            std::printf("round=%d %s us=%.3f weight_GB_s=%.2f\n", round + 1, labels[variant], us,
                        count * bytes_per_block[variant] / (us * 1000.0));
        }
    }

    CUDA_CHECK(hipEventDestroy(start));
    CUDA_CHECK(hipEventDestroy(stop));
    for (size_t variant = 0; variant < labels.size(); ++variant) {
        CUDA_CHECK(hipGraphExecDestroy(execs[variant]));
        CUDA_CHECK(hipFree(outputs[variant]));
    }
    CUDA_CHECK(hipFree(input_quantized));
    CUDA_CHECK(hipFree(input_device));
    CUDA_CHECK(hipFree(expanded_device));
    CUDA_CHECK(hipFree(packed_device));
    CUDA_CHECK(hipFree(payload_device));
    CUDA_CHECK(hipStreamDestroy(stream));
    return all_equal ? 0 : 2;
}
