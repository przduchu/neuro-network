#include <pl/softai/neuro/gpu/gpu_backend.h>

int pl_softai_neuro_gpu_is_available(void)
{
    return 0;
}

int pl_softai_neuro_gpu_dense_forward(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    const float *inputs,
    float *outputs)
{
    if (input_count == 0U || neuron_count == 0U || weights_row_major == NULL
        || biases == NULL || inputs == NULL || outputs == NULL) {
        return 1;
    }
    (void)input_count;
    (void)neuron_count;
    return 2;
}
