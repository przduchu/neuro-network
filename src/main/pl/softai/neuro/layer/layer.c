#include <stdlib.h>

#include <pl/softai/neuro/layer/layer.h>

struct pl_softai_neuro_layer {
    size_t input_count;
    size_t neuron_capacity;
    size_t neuron_count;
    pl_softai_neuro_neuron **neurons;
    const pl_softai_neuro_layer_compute *compute;
};

pl_softai_neuro_layer *pl_softai_neuro_layer_create_with_compute(
    size_t input_count,
    size_t neuron_capacity,
    const pl_softai_neuro_layer_compute *compute)
{
    pl_softai_neuro_layer *layer;

    if (input_count == 0U || neuron_capacity == 0U) {
        return NULL;
    }

    layer = (pl_softai_neuro_layer *)malloc(sizeof(*layer));
    if (layer == NULL) {
        return NULL;
    }

    layer->neurons = (pl_softai_neuro_neuron **)calloc(
        neuron_capacity, sizeof(pl_softai_neuro_neuron *));
    if (layer->neurons == NULL) {
        free(layer);
        return NULL;
    }

    layer->input_count = input_count;
    layer->neuron_capacity = neuron_capacity;
    layer->neuron_count = 0U;
    layer->compute = (compute != NULL)
        ? compute
        : pl_softai_neuro_layer_compute_create_cpu();
    return layer;
}

pl_softai_neuro_layer *pl_softai_neuro_layer_create(
    size_t input_count,
    size_t neuron_capacity)
{
    return pl_softai_neuro_layer_create_with_compute(
        input_count, neuron_capacity, NULL);
}

int pl_softai_neuro_layer_add(
    pl_softai_neuro_layer *layer,
    pl_softai_neuro_neuron *neuron)
{
    if (layer == NULL || neuron == NULL) {
        return 1;
    }
    if (layer->neuron_count >= layer->neuron_capacity) {
        return 1;
    }
    if (pl_softai_neuro_neuron_input_count(neuron) != layer->input_count) {
        return 1;
    }

    layer->neurons[layer->neuron_count] = neuron;
    layer->neuron_count += 1U;
    return 0;
}

void pl_softai_neuro_layer_destroy(pl_softai_neuro_layer *layer)
{
    size_t i;

    if (layer == NULL) {
        return;
    }

    for (i = 0; i < layer->neuron_count; ++i) {
        pl_softai_neuro_neuron_destroy(layer->neurons[i]);
    }
    free(layer->neurons);
    free(layer);
}

size_t pl_softai_neuro_layer_input_count(const pl_softai_neuro_layer *layer)
{
    if (layer == NULL) {
        return 0U;
    }
    return layer->input_count;
}

size_t pl_softai_neuro_layer_neuron_count(const pl_softai_neuro_layer *layer)
{
    if (layer == NULL) {
        return 0U;
    }
    return layer->neuron_count;
}

const pl_softai_neuro_layer_compute *pl_softai_neuro_layer_get_compute(
    const pl_softai_neuro_layer *layer)
{
    if (layer == NULL) {
        return NULL;
    }
    return layer->compute;
}

int pl_softai_neuro_layer_forward(
    const pl_softai_neuro_layer *layer,
    const float *inputs,
    size_t input_count,
    float *outputs,
    size_t output_capacity)
{
    if (layer == NULL || layer->compute == NULL || layer->compute->forward == NULL) {
        return 1;
    }
    return layer->compute->forward(
        layer->compute, layer, inputs, input_count, outputs, output_capacity);
}

pl_softai_neuro_neuron *pl_softai_neuro_layer_neuron_at(
    pl_softai_neuro_layer *layer,
    size_t index)
{
    if (layer == NULL || index >= layer->neuron_count) {
        return NULL;
    }
    return layer->neurons[index];
}

const pl_softai_neuro_neuron *pl_softai_neuro_layer_neuron_at_const(
    const pl_softai_neuro_layer *layer,
    size_t index)
{
    if (layer == NULL || index >= layer->neuron_count) {
        return NULL;
    }
    return layer->neurons[index];
}
