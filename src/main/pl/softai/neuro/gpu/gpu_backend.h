#ifndef PL_SOFTAI_NEURO_GPU_GPU_BACKEND_H
#define PL_SOFTAI_NEURO_GPU_GPU_BACKEND_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Public Facade over GPU Strategy + Abstract Factory (GoF).
 * dense_forward computes linear nets (Wx+b) only — Activation Strategy is host-side.
 * See docs/12-gpu-auto-detect.md and gpu_strategy.h.
 */
typedef struct pl_softai_neuro_gpu_device_info {
    int available;
    int device_index;
    int device_count;
    int compute_major;
    int compute_minor;
    int sm;
    int recommended_threads;
    unsigned long long total_memory_bytes;
    char name[256];
    char backend_id[32]; /* "cuda" | "none" */
} pl_softai_neuro_gpu_device_info;

typedef struct pl_softai_neuro_gpu_backend {
    pl_softai_neuro_gpu_device_info info;
    int (*dense_forward)(
        size_t input_count,
        size_t neuron_count,
        const float *weights_row_major,
        const float *biases,
        const float *inputs,
        float *outputs);
} pl_softai_neuro_gpu_backend;

/** Facade: Strategy selected by Abstract Factory for this host. */
const pl_softai_neuro_gpu_backend *pl_softai_neuro_gpu_backend_auto(void);

void pl_softai_neuro_gpu_probe(pl_softai_neuro_gpu_device_info *out);
int pl_softai_neuro_gpu_is_available(void);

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
