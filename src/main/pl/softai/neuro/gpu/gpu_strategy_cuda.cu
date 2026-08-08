#include <cuda_runtime.h>

#include <cstddef>
#include <cstring>

#include <pl/softai/neuro/gpu/gpu_strategy.h>

static pl_softai_neuro_gpu_strategy g_cuda_strategy;
static int g_cuda_ready = 0;

/**
 * LaunchConfig Strategy table (Factory configures at init).
 * Rows ordered by descending min compute major.
 */
typedef struct pl_softai_neuro_cuda_launch_policy {
    int min_major;
    int threads;
} pl_softai_neuro_cuda_launch_policy;

static const pl_softai_neuro_cuda_launch_policy g_launch_policies[] = {
    {8, 256},
    {7, 128},
    {0, 64},
};

static int launch_threads_for_sm(int compute_major)
{
    size_t i;
    for (i = 0; i < sizeof(g_launch_policies) / sizeof(g_launch_policies[0]); ++i) {
        if (compute_major >= g_launch_policies[i].min_major) {
            return g_launch_policies[i].threads;
        }
    }
    return 64;
}

static int pick_best_device(int device_count, int *out_index, cudaDeviceProp *out_prop)
{
    int i;
    int best = -1;
    size_t best_mem = 0;

    for (i = 0; i < device_count; ++i) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
            continue;
        }
        if (prop.totalGlobalMem >= best_mem) {
            best_mem = prop.totalGlobalMem;
            best = i;
            *out_prop = prop;
        }
    }
    *out_index = best;
    return best >= 0 ? 0 : 1;
}

__global__ void dense_forward_kernel(
    size_t input_count,
    size_t neuron_count,
    const float *weights,
    const float *biases,
    const float *inputs,
    float *outputs)
{
    size_t n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= neuron_count) {
        return;
    }
    /* Dense linear only — Activation Strategy applied on host (Bridge). */
    float h = biases[n];
    size_t i;
    const float *wrow = weights + n * input_count;
    for (i = 0; i < input_count; ++i) {
        h += wrow[i] * inputs[i];
    }
    outputs[n] = h;
}

static int cuda_dense_forward(
    const pl_softai_neuro_gpu_strategy *self,
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    const float *inputs,
    float *outputs)
{
    float *d_w = nullptr;
    float *d_b = nullptr;
    float *d_x = nullptr;
    float *d_y = nullptr;
    size_t w_bytes;
    cudaError_t err;
    int threads;
    int blocks;

    if (self == nullptr || input_count == 0 || neuron_count == 0
        || weights_row_major == nullptr || biases == nullptr || inputs == nullptr
        || outputs == nullptr) {
        return 1;
    }
    if (!self->info.available) {
        return 2;
    }
    if (cudaSetDevice(self->info.device_index) != cudaSuccess) {
        return 2;
    }

    w_bytes = neuron_count * input_count * sizeof(float);
    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess) {
        return 2;
    }
    if (cudaMalloc(&d_b, neuron_count * sizeof(float)) != cudaSuccess) {
        cudaFree(d_w);
        return 2;
    }
    if (cudaMalloc(&d_x, input_count * sizeof(float)) != cudaSuccess) {
        cudaFree(d_w);
        cudaFree(d_b);
        return 2;
    }
    if (cudaMalloc(&d_y, neuron_count * sizeof(float)) != cudaSuccess) {
        cudaFree(d_w);
        cudaFree(d_b);
        cudaFree(d_x);
        return 2;
    }

    cudaMemcpy(d_w, weights_row_major, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, biases, neuron_count * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, inputs, input_count * sizeof(float), cudaMemcpyHostToDevice);

    threads = self->info.recommended_threads > 0 ? self->info.recommended_threads : 256;
    blocks = (int)((neuron_count + (size_t)threads - 1U) / (size_t)threads);
    dense_forward_kernel<<<blocks, threads>>>(
        input_count, neuron_count, d_w, d_b, d_x, d_y);

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_w);
        cudaFree(d_b);
        cudaFree(d_x);
        cudaFree(d_y);
        return 2;
    }

    cudaMemcpy(outputs, d_y, neuron_count * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_w);
    cudaFree(d_b);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}

extern "C" const pl_softai_neuro_gpu_strategy *pl_softai_neuro_gpu_strategy_try_create_cuda(void)
{
    int count = 0;
    int best = -1;
    cudaDeviceProp prop;

    if (g_cuda_ready) {
        return g_cuda_strategy.info.available ? &g_cuda_strategy : nullptr;
    }

    std::memset(&g_cuda_strategy, 0, sizeof(g_cuda_strategy));
    g_cuda_strategy.info.device_index = -1;
    std::strncpy(g_cuda_strategy.info.name, "none", sizeof(g_cuda_strategy.info.name) - 1U);
    std::strncpy(
        g_cuda_strategy.info.backend_id,
        "none",
        sizeof(g_cuda_strategy.info.backend_id) - 1U);
    g_cuda_strategy.dense_forward = cuda_dense_forward;
    g_cuda_ready = 1;

    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return nullptr;
    }
    if (pick_best_device(count, &best, &prop) != 0) {
        return nullptr;
    }

    g_cuda_strategy.info.available = 1;
    g_cuda_strategy.info.device_count = count;
    g_cuda_strategy.info.device_index = best;
    g_cuda_strategy.info.compute_major = prop.major;
    g_cuda_strategy.info.compute_minor = prop.minor;
    g_cuda_strategy.info.sm = prop.major * 10 + prop.minor;
    g_cuda_strategy.info.total_memory_bytes = (unsigned long long)prop.totalGlobalMem;
    g_cuda_strategy.info.recommended_threads = launch_threads_for_sm(prop.major);
    std::strncpy(g_cuda_strategy.info.name, prop.name, sizeof(g_cuda_strategy.info.name) - 1U);
    std::strncpy(
        g_cuda_strategy.info.backend_id,
        "cuda",
        sizeof(g_cuda_strategy.info.backend_id) - 1U);
    return &g_cuda_strategy;
}
