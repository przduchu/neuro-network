#ifndef PL_SOFTAI_NEURO_MLP_MLP_TRAIN_BACKPROP_H
#define PL_SOFTAI_NEURO_MLP_MLP_TRAIN_BACKPROP_H

#include <stddef.h>

#include <pl/softai/neuro/mlp/mlp.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Template Method hook (Strategy): output-layer delta for one output unit.
 * MSE + any activation: (target - y) * gprime.
 * BCE + sigmoid output:  (target - y)  (gprime cancels analytically).
 */
typedef float (*pl_softai_neuro_output_delta_fn)(
    float target,
    float y,
    float gprime);

/**
 * Shared backprop skeleton (Template Method): forward → output deltas via
 * hook → hidden deltas (chain rule with activation derivative) → apply
 * per-neuron updates at learning_rate. Internal — not public engine ABI.
 */
int pl_softai_neuro_mlp_train_backprop_step(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    pl_softai_neuro_output_delta_fn output_delta);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_MLP_MLP_TRAIN_BACKPROP_H */
