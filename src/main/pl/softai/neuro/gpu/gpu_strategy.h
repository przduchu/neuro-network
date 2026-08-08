#ifndef PL_SOFTAI_NEURO_GPU_GPU_STRATEGY_H
#define PL_SOFTAI_NEURO_GPU_GPU_STRATEGY_H

#include <pl/softai/neuro/gpu/gpu_backend.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Strategy (GoF): GPU compute behavior.
 * Concrete strategies: none (unavailable) and cuda.
 */
typedef struct pl_softai_neuro_gpu_strategy {
    pl_softai_neuro_gpu_device_info info;
    int (*dense_forward)(
        const struct pl_softai_neuro_gpu_strategy *self,
        size_t input_count,
        size_t neuron_count,
        const float *weights_row_major,
        const float *biases,
        const float *inputs,
        float *outputs);
} pl_softai_neuro_gpu_strategy;

/** Factory Method: concrete Strategy "none". Always available. */
const pl_softai_neuro_gpu_strategy *pl_softai_neuro_gpu_strategy_create_none(void);

/**
 * Factory Method: concrete Strategy "cuda" when linked with CUDA build.
 * Returns NULL when CUDA strategy is not present/usable.
 */
const pl_softai_neuro_gpu_strategy *pl_softai_neuro_gpu_strategy_try_create_cuda(void);

/**
 * Abstract Factory: pick the best concrete Strategy for this host.
 * Prefers CUDA when factory produces a usable strategy; else none.
 */
const pl_softai_neuro_gpu_strategy *pl_softai_neuro_gpu_strategy_create_auto(void);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_GPU_GPU_STRATEGY_H */
