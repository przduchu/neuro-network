#include <stddef.h>

#include <pl/softai/neuro/layer/layer.h>

pl_softai_neuro_layer *pl_softai_neuro_layer_create_dense_with_compute(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    pl_softai_neuro_neuron_factory_fn neuron_factory,
    const pl_softai_neuro_layer_compute *compute)
{
    pl_softai_neuro_layer *layer;
    size_t i;

    if (input_count == 0U || neuron_count == 0U
        || weights_row_major == NULL || biases == NULL
        || neuron_factory == NULL) {
        return NULL;
    }

    layer = pl_softai_neuro_layer_create_with_compute(
        input_count, neuron_count, compute);
    if (layer == NULL) {
        return NULL;
    }

    for (i = 0; i < neuron_count; ++i) {
        pl_softai_neuro_neuron *neuron = neuron_factory(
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

pl_softai_neuro_layer *pl_softai_neuro_layer_create_dense(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    pl_softai_neuro_neuron_factory_fn neuron_factory)
{
    return pl_softai_neuro_layer_create_dense_with_compute(
        input_count,
        neuron_count,
        weights_row_major,
        biases,
        neuron_factory,
        NULL);
}

pl_softai_neuro_layer *pl_softai_neuro_layer_create_step(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases)
{
    return pl_softai_neuro_layer_create_dense(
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
    return pl_softai_neuro_layer_create_dense(
        input_count,
        neuron_count,
        weights_row_major,
        biases,
        pl_softai_neuro_neuron_create_sigmoid);
}

pl_softai_neuro_layer *pl_softai_neuro_layer_create_tanh(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases)
{
    return pl_softai_neuro_layer_create_dense(
        input_count,
        neuron_count,
        weights_row_major,
        biases,
        pl_softai_neuro_neuron_create_tanh);
}

pl_softai_neuro_layer *pl_softai_neuro_layer_create_relu(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases)
{
    return pl_softai_neuro_layer_create_dense(
        input_count,
        neuron_count,
        weights_row_major,
        biases,
        pl_softai_neuro_neuron_create_relu);
}
