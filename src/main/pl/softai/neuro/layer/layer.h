#ifndef PL_SOFTAI_NEURO_LAYER_LAYER_H
#define PL_SOFTAI_NEURO_LAYER_LAYER_H

#include <stddef.h>

#include <pl/softai/neuro/layer/layer_compute.h>
#include <pl/softai/neuro/neuron/neuron.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Composite (GoF): a layer is a collection of neurons sharing one input vector.
 * Package: pl.softai.neuro.layer
 */
typedef struct pl_softai_neuro_layer pl_softai_neuro_layer;

/**
 * Factory: empty layer with fixed input size and neuron capacity.
 * Uses CPU Bridge compute by default.
 * Neurons are added via pl_softai_neuro_layer_add (layer takes ownership).
 */
pl_softai_neuro_layer *pl_softai_neuro_layer_create(
    size_t input_count,
    size_t neuron_capacity);

/**
 * Factory with injected Bridge compute implementor (NULL → CPU).
 */
pl_softai_neuro_layer *pl_softai_neuro_layer_create_with_compute(
    size_t input_count,
    size_t neuron_capacity,
    const pl_softai_neuro_layer_compute *compute);

/**
 * Factory: homogeneous step layer.
 * weights_row_major: neuron_count rows × input_count cols.
 * biases: neuron_count values.
 */
pl_softai_neuro_layer *pl_softai_neuro_layer_create_step(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases);

/**
 * Factory: homogeneous sigmoid layer (same layout as create_step).
 */
pl_softai_neuro_layer *pl_softai_neuro_layer_create_sigmoid(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases);

pl_softai_neuro_layer *pl_softai_neuro_layer_create_tanh(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases);

pl_softai_neuro_layer *pl_softai_neuro_layer_create_relu(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases);

/**
 * Add a neuron to the composite. Layer owns the neuron afterwards.
 * Neuron input_count must match the layer. Returns 0 on success.
 */
int pl_softai_neuro_layer_add(
    pl_softai_neuro_layer *layer,
    pl_softai_neuro_neuron *neuron);

void pl_softai_neuro_layer_destroy(pl_softai_neuro_layer *layer);

size_t pl_softai_neuro_layer_input_count(const pl_softai_neuro_layer *layer);
size_t pl_softai_neuro_layer_neuron_count(const pl_softai_neuro_layer *layer);

const pl_softai_neuro_layer_compute *pl_softai_neuro_layer_get_compute(
    const pl_softai_neuro_layer *layer);

/**
 * Forward via the layer's Bridge compute implementor.
 * outputs length must be >= neuron_count. Returns 0 on success.
 */
int pl_softai_neuro_layer_forward(
    const pl_softai_neuro_layer *layer,
    const float *inputs,
    size_t input_count,
    float *outputs,
    size_t output_capacity);

pl_softai_neuro_neuron *pl_softai_neuro_layer_neuron_at(
    pl_softai_neuro_layer *layer,
    size_t index);

const pl_softai_neuro_neuron *pl_softai_neuro_layer_neuron_at_const(
    const pl_softai_neuro_layer *layer,
    size_t index);

/**
 * Homogeneous layer with injected neuron Factory + optional Bridge compute.
 * compute NULL → CPU Bridge.
 */
pl_softai_neuro_layer *pl_softai_neuro_layer_create_dense(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    pl_softai_neuro_neuron_factory_fn neuron_factory);

pl_softai_neuro_layer *pl_softai_neuro_layer_create_dense_with_compute(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    pl_softai_neuro_neuron_factory_fn neuron_factory,
    const pl_softai_neuro_layer_compute *compute);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_LAYER_LAYER_H */
