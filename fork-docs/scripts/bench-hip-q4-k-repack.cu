#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "ggml-cuda/dense-iq4-xs-repack.cuh"
#include "ggml-cuda/dense-q5-k-repack.cuh"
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

template <typename Block>
static bool read_weights(FILE * file, const gguf_context * model, int64_t index, std::vector<Block> & weights) {
    const size_t data_offset = gguf_get_data_offset(model);
    const size_t tensor_offset = gguf_get_tensor_offset(model, index);
    constexpr auto max_file_offset = std::numeric_limits<off_t>::max();
    return data_offset <= size_t(max_file_offset) && tensor_offset <= size_t(max_file_offset) - data_offset &&
           gguf_get_tensor_size(model, index) == weights.size() * sizeof(Block) &&
           fseeko(file, off_t(data_offset + tensor_offset), SEEK_SET) == 0 &&
           std::fread(weights.data(), sizeof(Block), weights.size(), file) == weights.size();
}

template <typename Launch>
static void measure_swiglu(hipStream_t stream, int iterations, const char * packed_label, const Launch & launch) {
    const std::array labels = {"mmvq_swiglu", packed_label};
    std::array<hipGraphExec_t, 2> graphs;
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

static bool select_device(int & device, hipDeviceProp_t & props) {
    CUDA_CHECK(hipGetDevice(&device));
    CUDA_CHECK(hipGetDeviceProperties(&props, device));
    if (std::strncmp(props.gcnArchName, "gfx906", 6) != 0 || props.warpSize != wave_size) {
        std::fprintf(stderr, "select a gfx906 with HIP_VISIBLE_DEVICES (got %s)\n", props.gcnArchName);
        return false;
    }
    return true;
}

static std::vector<float> make_input(int64_t columns) {
    std::vector<float> input(columns);
    uint32_t seed = 1;
    for (float & x : input) {
        seed = 1664525u * seed + 1013904223u;
        x = float(int(seed >> 16) - 32768) / 32768.0f;
    }
    return input;
}

template <typename Block>
static int run_swiglu(FILE * file, const gguf_context * model, const ggml_tensor & up, const ggml_tensor & gate,
                      int iterations, size_t packed_block_size, const char * label,
                      void (*prepare_weight)(void *, const ggml_tensor *, cudaStream_t),
                      void (*launch_pair)(void *, void *, const ggml_tensor *, const void *, float *, cudaStream_t)) {
    const int64_t columns = up.ne[0];
    const int64_t rows = up.ne[1];
    const size_t count = ggml_nelements(&up) / QK_K;
    std::vector<Block> up_weights(count);
    std::vector<Block> gate_weights(count);
    if (!read_weights(file, model, gguf_find_tensor(model, up.name), up_weights) ||
        !read_weights(file, model, gguf_find_tensor(model, gate.name), gate_weights)) {
        std::fprintf(stderr, "could not read %s and %s\n", up.name, gate.name);
        return 1;
    }

    int device = 0;
    hipDeviceProp_t props;
    if (!select_device(device, props)) {
        return 1;
    }

    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_cuda_init(device), ggml_backend_free);
    if (!backend) {
        return 1;
    }
    auto & cuda_context = *static_cast<ggml_backend_cuda_context *>(backend->context);
    const hipStream_t stream = cuda_context.stream();
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> weights_buffer(
        ggml_backend_alloc_buffer(backend.get(), count * sizeof(Block)), ggml_backend_buffer_free);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ops(
        ggml_init({2 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!weights_buffer || !ops) {
        return 1;
    }
    ggml_backend_buffer_set_usage(weights_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_tensor original_up = up;
    original_up.data = ggml_backend_buffer_get_base(weights_buffer.get());
    original_up.buffer = weights_buffer.get();
    CUDA_CHECK(hipMemcpy(original_up.data, up_weights.data(), count * sizeof(Block), hipMemcpyHostToDevice));
    ggml_tensor original_gate = gate;
    original_gate.data = upload(gate_weights);

    auto * input = ggml_new_tensor_1d(ops.get(), GGML_TYPE_F32, columns);
    auto * output = ggml_new_tensor_1d(ops.get(), GGML_TYPE_F32, rows);
    input->data = upload(make_input(columns));
    CUDA_CHECK(hipMalloc(&output->data, rows * sizeof(float)));
    const int64_t padded = GGML_PAD(columns, MATRIX_ROW_PADDING);
    block_q8_1 * input_quantized = nullptr;
    float * result_device = nullptr;
    void * up_packed = nullptr;
    void * gate_packed = nullptr;
    CUDA_CHECK(hipMalloc(&input_quantized, padded / QK8_1 * sizeof(block_q8_1)));
    CUDA_CHECK(hipMalloc(&result_device, rows * sizeof(float)));
    CUDA_CHECK(hipMalloc(&up_packed, count * packed_block_size));
    CUDA_CHECK(hipMalloc(&gate_packed, count * packed_block_size));
    prepare_weight(up_packed, &original_up, stream);
    prepare_weight(gate_packed, &original_gate, stream);

    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.gate = &original_gate;
    fusion.glu_op = GGML_GLU_OP_SWIGLU;
    const auto launch = [&](size_t variant) {
        if (variant == 0) {
            ggml_cuda_mul_mat_vec_q(cuda_context, &original_up, input, nullptr, output, &fusion);
        } else {
            quantize_row_q8_1_cuda(static_cast<const float *>(input->data), input_quantized, columns, columns, columns, columns,
                                  padded, 1, 1, 1, stream);
            launch_pair(up_packed, gate_packed, &original_up, input_quantized, result_device, stream);
        }
    };

    std::printf("swiglu_pair up=%s gate=%s type=%s K=%lld rows=%lld resident_packed_bytes=%zu iterations=%d\n",
                up.name, gate.name, ggml_type_name(up.type), (long long) columns, (long long) rows, 2 * count * packed_block_size, iterations);
    std::vector<float> reference(rows);
    std::vector<float> result(rows);
    launch(0);
    launch(1);
    CUDA_CHECK(hipGetLastError());
    CUDA_CHECK(hipMemcpyAsync(reference.data(), output->data, rows * sizeof(float), hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipMemcpyAsync(result.data(), result_device, rows * sizeof(float), hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    bool all_equal = true;
    compare(label, reference, result, all_equal);
    measure_swiglu(stream, iterations, label, launch);

    CUDA_CHECK(hipFree(gate_packed));
    CUDA_CHECK(hipFree(up_packed));
    CUDA_CHECK(hipFree(result_device));
    CUDA_CHECK(hipFree(input_quantized));
    CUDA_CHECK(hipFree(output->data));
    CUDA_CHECK(hipFree(input->data));
    CUDA_CHECK(hipFree(original_gate.data));
    return all_equal ? 0 : 2;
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
    const char * gate_name = argc == 5 ? argv[4] : nullptr;
    if (index < 0 || !tensor || (tensor->type != GGML_TYPE_Q4_K && !(gate_name && (tensor->type == GGML_TYPE_Q5_K || tensor->type == GGML_TYPE_IQ4_XS))) ||
        ggml_n_dims(tensor) != 2 ||
        tensor->ne[0] < QK_K * wave_size * waves_per_row / lanes_per_block ||
        tensor->ne[0] > INT32_MAX || tensor->ne[1] > INT32_MAX ||
        tensor->ne[0] % QK_K != 0 || ggml_nelements(tensor) / QK_K > INT32_MAX / lanes_per_block) {
        std::fprintf(stderr, "%s must be a supported Q4_K matrix or a Q5_K or IQ4_XS pair with K >= 2048\n", name);
        return 1;
    }

    if (gate_name) {
        const auto * gate = ggml_get_tensor(ggml.get(), gate_name);
        if (!gate || gate->type != tensor->type || !ggml_are_same_shape(tensor, gate)) {
            std::fprintf(stderr, "%s must match the type and shape of %s\n", gate_name, name);
            return 1;
        }
        if (tensor->type == GGML_TYPE_IQ4_XS) {
            return run_swiglu<block_iq4_xs>(file.get(), model.get(), *tensor, *gate, iterations,
                dense_iq4_xs_repack::packed_block_size, "gpu_pack_136b_one_wave_swiglu",
                dense_iq4_xs_repack::prepare, dense_iq4_xs_repack::launch_swiglu);
        }
        if (tensor->type == GGML_TYPE_Q5_K) {
            return run_swiglu<block_q5_K>(file.get(), model.get(), *tensor, *gate, iterations,
                sizeof(dense_q5_k_repack::payload_block) + sizeof(expanded_metadata), "gpu_pack_180b_one_wave_swiglu",
                dense_q5_k_repack::prepare, dense_q5_k_repack::launch_swiglu);
        }
        return run_swiglu<block_q4_K>(file.get(), model.get(), *tensor, *gate, iterations,
            lanes_per_block * sizeof(int2) + sizeof(expanded_metadata), "gpu_pack_148b_one_wave_swiglu",
            prepare, launch_swiglu);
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
    hipDeviceProp_t props;
    if (!select_device(device, props)) {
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

    const auto input = make_input(columns);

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
