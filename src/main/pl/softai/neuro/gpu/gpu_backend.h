#ifndef PL_SOFTAI_NEURO_GPU_GPU_BACKEND_H
#define PL_SOFTAI_NEURO_GPU_GPU_BACKEND_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Bridge: GPU backend for layer-style forward (same I/O contract as CPU layer).
 * Built with CUDA when toolkit is present; otherwise stub reports unavailable.
 */
int pl_softai_neuro_gpu_is_available(void);

/**
 * Dense layer forward on GPU (or unavailable).
 * weights_row_major: neuron_count * input_count
 * Returns 0 ok, 1 bad args, 2 backend unavailable.
 */
int pl_softai_neuro_gpu_dense_forward(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    const float *inputs,
    float *outputs);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_GPU_GPU_BACKEND_H */
