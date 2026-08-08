#ifndef PL_SOFTAI_NEURO_NEURON_ACTIVATION_H
#define PL_SOFTAI_NEURO_NEURON_ACTIVATION_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Strategy (GoF): activation + derivative for backprop.
 * id names the concrete Strategy for Factories / serialize (not a mode enum).
 * derivative may be NULL for non-differentiable activations (e.g. step).
 */
typedef float (*pl_softai_neuro_activation_fn)(float h, void *ctx);
typedef float (*pl_softai_neuro_activation_deriv_fn)(float y, float h, void *ctx);

typedef struct pl_softai_neuro_activation {
    const char *id;
    pl_softai_neuro_activation_fn apply;
    pl_softai_neuro_activation_deriv_fn derivative;
    void *ctx;
} pl_softai_neuro_activation;

float pl_softai_neuro_activation_step(float h, void *ctx);
float pl_softai_neuro_activation_sigmoid(float h, void *ctx);
float pl_softai_neuro_activation_tanh(float h, void *ctx);
float pl_softai_neuro_activation_relu(float h, void *ctx);

float pl_softai_neuro_activation_deriv_sigmoid(float y, float h, void *ctx);
float pl_softai_neuro_activation_deriv_tanh(float y, float h, void *ctx);
float pl_softai_neuro_activation_deriv_relu(float y, float h, void *ctx);

pl_softai_neuro_activation pl_softai_neuro_activation_strategy_step(void);
pl_softai_neuro_activation pl_softai_neuro_activation_strategy_sigmoid(void);
pl_softai_neuro_activation pl_softai_neuro_activation_strategy_tanh(void);
pl_softai_neuro_activation pl_softai_neuro_activation_strategy_relu(void);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_NEURON_ACTIVATION_H */
