#ifndef PL_SOFTAI_NEURO_GPU_GPU_BACKEND_H
#define PL_SOFTAI_NEURO_GPU_GPU_BACKEND_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Auto-detected GPU / backend description.
 * Factory + Strategy (GoF): mechanisms adapt to probed hardware, no flip-flags.
 */
typedef struct pl_softai_neuro_gpu_device_info {
    int available;                 /* 1 if a usable accelerator backend exists */
    int device_index;              /* selected CUDA device, or -1 */
    int device_count;              /* CUDA devices visible, else 0 */
    int compute_major;             /* e.g. 8 for Ada/Ampere */
    int compute_minor;             /* e.g. 9 for sm_89 */
    int sm;                        /* major*10 + minor (89 for RTX 4090) */
    int recommended_threads;       /* launch hint adapted to GPU class */
    unsigned long long total_memory_bytes;
    char name[256];                /* cudaDeviceProp.name or "none" */
    char backend_id[32];           /* "cuda" | "none" */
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

/** Probe host once and return selected backend Strategy (cuda or none/stub). */
const pl_softai_neuro_gpu_backend *pl_softai_neuro_gpu_backend_auto(void);

/** Fill info from auto backend (always succeeds; available may be 0). */
void pl_softai_neuro_gpu_probe(pl_softai_neuro_gpu_device_info *out);

/** 1 if auto backend reports a usable GPU accelerator. */
int pl_softai_neuro_gpu_is_available(void);

/**
 * Dense layer forward via auto-selected backend.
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
