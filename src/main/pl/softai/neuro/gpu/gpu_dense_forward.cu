#include <cuda_runtime.h>

#include <cstring>

#include <pl/softai/neuro/gpu/gpu_backend.h>

static pl_softai_neuro_gpu_backend g_cuda_backend;
static int g_cuda_ready = 0;
static void cuda_backend_init(void);

static int recommend_threads(int compute_major, int multiprocessor_count)
{
    (void)multiprocessor_count;
    if (compute_major >= 8) {
        return 256;
    }
    if (compute_major >= 7) {
        return 128;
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
    float h = biases[n];
    size_t i;
    const float *wrow = weights + n * input_count;
    for (i = 0; i < input_count; ++i) {
        h += wrow[i] * inputs[i];
    }
    outputs[n] = 1.0f / (1.0f + expf(-h));
}

static int cuda_dense_forward(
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

    if (input_count == 0 || neuron_count == 0 || weights_row_major == nullptr
        || biases == nullptr || inputs == nullptr || outputs == nullptr) {
        return 1;
    }
    if (!g_cuda_ready) {
        cuda_backend_init();
        g_cuda_ready = 1;
    }
    if (!g_cuda_backend.info.available) {
        return 2;
    }

    if (cudaSetDevice(g_cuda_backend.info.device_index) != cudaSuccess) {
        return 2;
    }

    w_bytes = neuron_count * input_count * sizeof(float);
    err = cudaMalloc(&d_w, w_bytes);
    if (err != cudaSuccess) {
        return 2;
    }
    err = cudaMalloc(&d_b, neuron_count * sizeof(float));
    if (err != cudaSuccess) {
        cudaFree(d_w);
        return 2;
    }
    err = cudaMalloc(&d_x, input_count * sizeof(float));
    if (err != cudaSuccess) {
        cudaFree(d_w);
        cudaFree(d_b);
        return 2;
    }
    err = cudaMalloc(&d_y, neuron_count * sizeof(float));
    if (err != cudaSuccess) {
        cudaFree(d_w);
        cudaFree(d_b);
        cudaFree(d_x);
        return 2;
    }

    cudaMemcpy(d_w, weights_row_major, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, biases, neuron_count * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, inputs, input_count * sizeof(float), cudaMemcpyHostToDevice);

    threads = g_cuda_backend.info.recommended_threads > 0
        ? g_cuda_backend.info.recommended_threads
        : 256;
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

static void cuda_backend_init(void)
{
    int count = 0;
    int best = -1;
    cudaDeviceProp prop;

    std::memset(&g_cuda_backend, 0, sizeof(g_cuda_backend));
    g_cuda_backend.info.device_index = -1;
    std::strncpy(g_cuda_backend.info.name, "none", sizeof(g_cuda_backend.info.name) - 1U);
    std::strncpy(g_cuda_backend.info.backend_id, "none", sizeof(g_cuda_backend.info.backend_id) - 1U);
    g_cuda_backend.dense_forward = cuda_dense_forward;

    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return;
    }
    if (pick_best_device(count, &best, &prop) != 0) {
        return;
    }

    g_cuda_backend.info.available = 1;
    g_cuda_backend.info.device_count = count;
    g_cuda_backend.info.device_index = best;
    g_cuda_backend.info.compute_major = prop.major;
    g_cuda_backend.info.compute_minor = prop.minor;
    g_cuda_backend.info.sm = prop.major * 10 + prop.minor;
    g_cuda_backend.info.total_memory_bytes = (unsigned long long)prop.totalGlobalMem;
    g_cuda_backend.info.recommended_threads =
        recommend_threads(prop.major, prop.multiProcessorCount);
    std::strncpy(g_cuda_backend.info.name, prop.name, sizeof(g_cuda_backend.info.name) - 1U);
    std::strncpy(g_cuda_backend.info.backend_id, "cuda", sizeof(g_cuda_backend.info.backend_id) - 1U);
}

extern "C" const pl_softai_neuro_gpu_backend *pl_softai_neuro_gpu_backend_auto(void)
{
    if (!g_cuda_ready) {
        cuda_backend_init();
        g_cuda_ready = 1;
    }
    return &g_cuda_backend;
}

extern "C" void pl_softai_neuro_gpu_probe(pl_softai_neuro_gpu_device_info *out)
{
    const pl_softai_neuro_gpu_backend *backend = pl_softai_neuro_gpu_backend_auto();
    if (out == NULL) {
        return;
    }
    *out = backend->info;
}

extern "C" int pl_softai_neuro_gpu_is_available(void)
{
    return pl_softai_neuro_gpu_backend_auto()->info.available;
}

extern "C" int pl_softai_neuro_gpu_dense_forward(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    const float *inputs,
    float *outputs)
{
    return pl_softai_neuro_gpu_backend_auto()->dense_forward(
        input_count,
        neuron_count,
        weights_row_major,
        biases,
        inputs,
        outputs);
}
