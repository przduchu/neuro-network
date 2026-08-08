#include <stddef.h>

#include <pl/softai/neuro/layer/layer.h>

static pl_softai_neuro_layer *create_homogeneous(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    pl_softai_neuro_neuron *(*create_neuron)(
        size_t input_count,
        const float *weights,
        float bias))
{
    pl_softai_neuro_layer *layer;
    size_t i;

    if (input_count == 0U || neuron_count == 0U
        || weights_row_major == NULL || biases == NULL
        || create_neuron == NULL) {
        return NULL;
    }

    layer = pl_softai_neuro_layer_create(input_count, neuron_count);
    if (layer == NULL) {
        return NULL;
    }

    for (i = 0; i < neuron_count; ++i) {
        pl_softai_neuro_neuron *neuron = create_neuron(
            input_count,
            weights_row_major + (i * input_count),
            biases[i]);
        if (neuron == NULL || pl_softai_neuro_layer_add(layer, neuron) != 0) {
            pl_softai_neuro_neuron_destroy(neuron);
            pl_softai_neuro_layer_destroy(layer);
            return NULL;
        }
    }

    return layer;
}

pl_softai_neuro_layer *pl_softai_neuro_layer_create_step(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases)
{
    return create_homogeneous(
        input_count,
        neuron_count,
        weights_row_major,
        biases,
        pl_softai_neuro_neuron_create_step);
}

pl_softai_neuro_layer *pl_softai_neuro_layer_create_sigmoid(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases)
{
    return create_homogeneous(
        input_count,
        neuron_count,
        weights_row_major,
        biases,
        pl_softai_neuro_neuron_create_sigmoid);
}
