#include <cuda_runtime.h>

#include <pl/softai/neuro/gpu/gpu_backend.h>

extern "C" int pl_softai_neuro_gpu_is_available(void)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        return 0;
    }
    return count > 0 ? 1 : 0;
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
    /* sigmoid to match common MLP path */
    outputs[n] = 1.0f / (1.0f + expf(-h));
}

extern "C" int pl_softai_neuro_gpu_dense_forward(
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

    if (input_count == 0 || neuron_count == 0 || weights_row_major == nullptr
        || biases == nullptr || inputs == nullptr || outputs == nullptr) {
        return 1;
    }
    if (!pl_softai_neuro_gpu_is_available()) {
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

    {
        int threads = 256;
        int blocks = (int)((neuron_count + threads - 1) / threads);
        dense_forward_kernel<<<blocks, threads>>>(
            input_count, neuron_count, d_w, d_b, d_x, d_y);
    }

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
