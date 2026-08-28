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
 * Factory Method core: sizes [input, h1, ..., output], length >= 2.
 * neuron_factory selects Activation Strategy per neuron.
 * compute NULL → CPU Bridge on each layer.
 */
pl_softai_neuro_mlp *pl_softai_neuro_mlp_create(
    const size_t *sizes,
    size_t size_count,
    unsigned seed,
    pl_softai_neuro_neuron_factory_fn neuron_factory,
    const pl_softai_neuro_layer_compute *compute);

/** Convenience Factory Methods for common Activation Strategies. */
pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_sigmoid(
    const size_t *sizes,
    size_t size_count,
    unsigned seed);

pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_tanh(
    const size_t *sizes,
    size_t size_count,
    unsigned seed);

pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_relu(
    const size_t *sizes,
    size_t size_count,
    unsigned seed);

/**
 * Generalized Factory Method: per-layer Activation Strategy factories
 * (size_count-1 entries) and optional per-layer uniform init limits
 * (weights/biases ~ Uniform(-limit, limit); NULL → legacy Uniform(-0.5,0.5)).
 */
pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_layered(
    const size_t *sizes,
    size_t size_count,
    unsigned seed,
    const pl_softai_neuro_neuron_factory_fn *factories,
    const float *weight_limits,
    const pl_softai_neuro_layer_compute *compute);

/**
 * ABI 1.4 classifier recipe: hidden ReLU (He-uniform init) + sigmoid output
 * (Xavier-uniform init). Pair with the BCE train Command for P-style targets.
 */
pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_relu_sigmoid(
    const size_t *sizes,
    size_t size_count,
    unsigned seed);

/**
 * Abstract Factory composition: Activation Factory Method + layer compute auto.
 */
pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_auto(
    const size_t *sizes,
    size_t size_count,
    unsigned seed,
    pl_softai_neuro_neuron_factory_fn neuron_factory);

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
 * Width of the LAST hidden layer (the learned representation consumers may
 * read via forward_hidden). 0 when the net has no hidden layer.
 */
size_t pl_softai_neuro_mlp_hidden_count(const pl_softai_neuro_mlp *mlp);

/**
 * Forward, then copy the LAST hidden layer activations into out.
 * out_capacity must be >= hidden_count. Fails when there is no hidden layer.
 * Returns 0 on success.
 */
int pl_softai_neuro_mlp_forward_hidden(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    float *out,
    size_t out_capacity);

/**
 * Convenience: build SGD train Command and execute (see mlp_train.h).
 */
int pl_softai_neuro_mlp_train_sgd(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate);

/**
 * Convenience: build weighted-SGD train Command and execute
 * (see mlp_train_weighted.h). weight scales this example's gradient:
 * 1.0 == plain SGD, 0.0 == no-op success, negative == error.
 */
int pl_softai_neuro_mlp_train_sgd_weighted(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight);

/**
 * Convenience: build BCE train Command and execute (see mlp_train.h).
 * Contract: sigmoid output layer, targets in [0,1]. ABI 1.4.
 */
int pl_softai_neuro_mlp_train_bce(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate);

/**
 * Command: decoupled weight decay w <- w*(1-rate) on every connection
 * weight (biases untouched). Compose after a train Command for an
 * AdamW-style regularized step. rate: 0 no-op, [0,1) valid. ABI 1.5.
 */
int pl_softai_neuro_mlp_weight_decay(pl_softai_neuro_mlp *mlp, float rate);

/**
 * Convenience: weighted BCE (Decorator, same weight contract as weighted
 * SGD: 1.0 plain, 0.0 no-op, negative error). ABI 1.4.
 */
int pl_softai_neuro_mlp_train_bce_weighted(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_MLP_MLP_H */
