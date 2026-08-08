#ifndef PL_SOFTAI_NEURO_NEURON_NEURON_H
#define PL_SOFTAI_NEURO_NEURON_NEURON_H

#include <stddef.h>

#include <pl/softai/neuro/cpu/dot.h>
#include <pl/softai/neuro/neuron/activation.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pl_softai_neuro_neuron pl_softai_neuro_neuron;

/**
 * Factory Method (GoF): neuron with step activation strategy.
 * Copies weights; returns NULL on invalid args or allocation failure.
 */
pl_softai_neuro_neuron *pl_softai_neuro_neuron_create_step(
    size_t input_count,
    const float *weights,
    float bias);

/**
 * Factory Method (GoF): neuron with sigmoid activation strategy.
 */
pl_softai_neuro_neuron *pl_softai_neuro_neuron_create_sigmoid(
    size_t input_count,
    const float *weights,
    float bias);

pl_softai_neuro_neuron *pl_softai_neuro_neuron_create_tanh(
    size_t input_count,
    const float *weights,
    float bias);

pl_softai_neuro_neuron *pl_softai_neuro_neuron_create_relu(
    size_t input_count,
    const float *weights,
    float bias);

/**
 * Create with injected Activation Strategy and default Dot Strategy.
 */
pl_softai_neuro_neuron *pl_softai_neuro_neuron_create(
    size_t input_count,
    const float *weights,
    float bias,
    pl_softai_neuro_activation activation);

/**
 * Create with injected Activation + Dot Strategies (Bridge leaf).
 */
pl_softai_neuro_neuron *pl_softai_neuro_neuron_create_with_dot(
    size_t input_count,
    const float *weights,
    float bias,
    pl_softai_neuro_activation activation,
    pl_softai_neuro_dot_strategy dot);

void pl_softai_neuro_neuron_destroy(pl_softai_neuro_neuron *neuron);

/**
 * Forward: y = g(sum_i w_i * x_i + b).
 * Returns 0 and does nothing useful if args invalid; prefer checking create.
 */
float pl_softai_neuro_neuron_forward(
    const pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count);

size_t pl_softai_neuro_neuron_input_count(const pl_softai_neuro_neuron *neuron);

/**
 * Apply weight/bias deltas (used by learning Commands).
 * weight_deltas length must equal input_count. Returns 0 on success.
 */
int pl_softai_neuro_neuron_adjust(
    pl_softai_neuro_neuron *neuron,
    const float *weight_deltas,
    float bias_delta);

const float *pl_softai_neuro_neuron_weights(const pl_softai_neuro_neuron *neuron);
float pl_softai_neuro_neuron_bias(const pl_softai_neuro_neuron *neuron);
pl_softai_neuro_activation pl_softai_neuro_neuron_activation(
    const pl_softai_neuro_neuron *neuron);

/** Net input h = b + sum w_i x_i (no activation). */
int pl_softai_neuro_neuron_net(
    const pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float *out_h);

/**
 * Factory Method registry: neuron factory for Activation Strategy id.
 * Returns NULL when id is unknown.
 */
typedef pl_softai_neuro_neuron *(*pl_softai_neuro_neuron_factory_fn)(
    size_t input_count,
    const float *weights,
    float bias);

pl_softai_neuro_neuron_factory_fn pl_softai_neuro_neuron_factory_for_activation_id(
    const char *id);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_NEURON_NEURON_H */
