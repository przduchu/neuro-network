#ifndef PL_SOFTAI_NEURO_LAYER_LAYER_COMPUTE_H
#define PL_SOFTAI_NEURO_LAYER_LAYER_COMPUTE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pl_softai_neuro_layer pl_softai_neuro_layer;

/**
 * Bridge implementor (GoF): how a layer computes forward.
 * Concrete: cpu (neuron loop), gpu (dense linear + host Activation Strategy).
 * Selected at composition time — never via use_gpu flip-flag in forward.
 */
typedef struct pl_softai_neuro_layer_compute {
    const char *id;
    int (*forward)(
        const struct pl_softai_neuro_layer_compute *self,
        const pl_softai_neuro_layer *layer,
        const float *inputs,
        size_t input_count,
        float *outputs,
        size_t output_capacity);
} pl_softai_neuro_layer_compute;

/** Factory Method: CPU Bridge implementor. */
const pl_softai_neuro_layer_compute *pl_softai_neuro_layer_compute_create_cpu(void);

/**
 * Factory Method: GPU Bridge when GPU Strategy is usable; else NULL.
 */
const pl_softai_neuro_layer_compute *pl_softai_neuro_layer_compute_try_create_gpu(void);

/**
 * Abstract Factory: prefer GPU Bridge, else CPU.
 */
const pl_softai_neuro_layer_compute *pl_softai_neuro_layer_compute_create_auto(void);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_LAYER_LAYER_COMPUTE_H */
