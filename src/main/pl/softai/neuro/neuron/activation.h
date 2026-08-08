#ifndef PL_SOFTAI_NEURO_NEURON_ACTIVATION_H
#define PL_SOFTAI_NEURO_NEURON_ACTIVATION_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Strategy (GoF): activation function applied to net input h.
 * No flip-flags — swap behavior by injecting a different strategy.
 */
typedef float (*pl_softai_neuro_activation_fn)(float h, void *ctx);

typedef struct pl_softai_neuro_activation {
    pl_softai_neuro_activation_fn apply;
    void *ctx;
} pl_softai_neuro_activation;

/** McCulloch–Pitts step: y = 1 if h >= 0, else 0. */
float pl_softai_neuro_activation_step(float h, void *ctx);

/** Logistic sigmoid: y = 1 / (1 + exp(-h)). */
float pl_softai_neuro_activation_sigmoid(float h, void *ctx);

pl_softai_neuro_activation pl_softai_neuro_activation_strategy_step(void);
pl_softai_neuro_activation pl_softai_neuro_activation_strategy_sigmoid(void);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_NEURON_ACTIVATION_H */
