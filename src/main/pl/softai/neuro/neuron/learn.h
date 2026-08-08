#ifndef PL_SOFTAI_NEURO_NEURON_LEARN_H
#define PL_SOFTAI_NEURO_NEURON_LEARN_H

#include <stddef.h>

#include <pl/softai/neuro/neuron/neuron.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Command + Strategy (GoF): one supervised learning step on a single neuron.
 * No training flip-flag on forward — learning is a separate operation.
 *
 * Returns 0 on success, non-zero on invalid arguments.
 */
typedef int (*pl_softai_neuro_learn_fn)(
    pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float target,
    float learning_rate,
    void *ctx);

typedef struct pl_softai_neuro_learn_rule {
    pl_softai_neuro_learn_fn apply;
    void *ctx;
} pl_softai_neuro_learn_rule;

/** Execute one learning command with the given rule strategy. */
int pl_softai_neuro_neuron_learn(
    pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float target,
    float learning_rate,
    pl_softai_neuro_learn_rule rule);

/**
 * Perceptron rule (Rosenblatt): update only when output != target.
 * Δw_i = η · (t − y) · x_i ,  Δb = η · (t − y)
 */
int pl_softai_neuro_learn_perceptron(
    pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float target,
    float learning_rate,
    void *ctx);

/**
 * Delta / LMS-style rule: always apply continuous error on output.
 * Δw_i = η · (t − y) · x_i ,  Δb = η · (t − y)
 */
int pl_softai_neuro_learn_delta(
    pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float target,
    float learning_rate,
    void *ctx);

pl_softai_neuro_learn_rule pl_softai_neuro_learn_rule_perceptron(void);
pl_softai_neuro_learn_rule pl_softai_neuro_learn_rule_delta(void);

/** Convenience Commands (Factory-style entry points for each rule). */
int pl_softai_neuro_neuron_learn_perceptron(
    pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float target,
    float learning_rate);

int pl_softai_neuro_neuron_learn_delta(
    pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float target,
    float learning_rate);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_NEURON_LEARN_H */
