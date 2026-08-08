#ifndef PL_SOFTAI_NEURO_MLP_MLP_H
#define PL_SOFTAI_NEURO_MLP_MLP_H

#include <stddef.h>

#include <pl/softai/neuro/layer/layer.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Composite of layers: multi-layer perceptron with own backprop.
 * Package: pl.softai.neuro.mlp
 */
typedef struct pl_softai_neuro_mlp pl_softai_neuro_mlp;

/**
 * sizes: [input, h1, ..., output], length >= 2.
 * Creates sigmoid layers with small deterministic pseudo-random weights.
 */
pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_sigmoid(
    const size_t *sizes,
    size_t size_count,
    unsigned seed);

void pl_softai_neuro_mlp_destroy(pl_softai_neuro_mlp *mlp);

size_t pl_softai_neuro_mlp_layer_count(const pl_softai_neuro_mlp *mlp);
size_t pl_softai_neuro_mlp_input_count(const pl_softai_neuro_mlp *mlp);
size_t pl_softai_neuro_mlp_output_count(const pl_softai_neuro_mlp *mlp);
pl_softai_neuro_layer *pl_softai_neuro_mlp_layer_at(
    pl_softai_neuro_mlp *mlp,
    size_t index);

int pl_softai_neuro_mlp_forward(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    float *outputs,
    size_t output_capacity);

/**
 * One supervised SGD step (online backprop) for a single sample.
 * learning_rate > 0. Returns 0 on success.
 */
int pl_softai_neuro_mlp_train_sgd(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_MLP_MLP_H */
