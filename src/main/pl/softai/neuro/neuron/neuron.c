#include <stdlib.h>
#include <string.h>

#include <pl/softai/neuro/neuron/neuron.h>

struct pl_softai_neuro_neuron {
    size_t input_count;
    float *weights;
    float bias;
    pl_softai_neuro_activation activation;
    pl_softai_neuro_dot_strategy dot;
};

pl_softai_neuro_neuron *pl_softai_neuro_neuron_create_with_dot(
    size_t input_count,
    const float *weights,
    float bias,
    pl_softai_neuro_activation activation,
    pl_softai_neuro_dot_strategy dot)
{
    pl_softai_neuro_neuron *neuron;
    float *weights_copy;

    if (input_count == 0U || weights == NULL || activation.apply == NULL
        || dot.apply == NULL) {
        return NULL;
    }

    neuron = (pl_softai_neuro_neuron *)malloc(sizeof(*neuron));
    if (neuron == NULL) {
        return NULL;
    }

    weights_copy = (float *)malloc(input_count * sizeof(float));
    if (weights_copy == NULL) {
        free(neuron);
        return NULL;
    }

    memcpy(weights_copy, weights, input_count * sizeof(float));

    neuron->input_count = input_count;
    neuron->weights = weights_copy;
    neuron->bias = bias;
    neuron->activation = activation;
    neuron->dot = dot;
    return neuron;
}

pl_softai_neuro_neuron *pl_softai_neuro_neuron_create(
    size_t input_count,
    const float *weights,
    float bias,
    pl_softai_neuro_activation activation)
{
    return pl_softai_neuro_neuron_create_with_dot(
        input_count,
        weights,
        bias,
        activation,
        pl_softai_neuro_dot_strategy_create_auto());
}

void pl_softai_neuro_neuron_destroy(pl_softai_neuro_neuron *neuron)
{
    if (neuron == NULL) {
        return;
    }
    free(neuron->weights);
    free(neuron);
}

float pl_softai_neuro_neuron_forward(
    const pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count)
{
    float h;

    if (neuron == NULL || inputs == NULL || input_count != neuron->input_count) {
        return 0.0f;
    }

    h = neuron->bias + neuron->dot.apply(neuron->weights, inputs, input_count);
    return neuron->activation.apply(h, neuron->activation.ctx);
}

size_t pl_softai_neuro_neuron_input_count(const pl_softai_neuro_neuron *neuron)
{
    if (neuron == NULL) {
        return 0U;
    }
    return neuron->input_count;
}

int pl_softai_neuro_neuron_adjust(
    pl_softai_neuro_neuron *neuron,
    const float *weight_deltas,
    float bias_delta)
{
    size_t i;

    if (neuron == NULL || weight_deltas == NULL) {
        return 1;
    }

    for (i = 0; i < neuron->input_count; ++i) {
        neuron->weights[i] += weight_deltas[i];
    }
    neuron->bias += bias_delta;
    return 0;
}

const float *pl_softai_neuro_neuron_weights(const pl_softai_neuro_neuron *neuron)
{
    if (neuron == NULL) {
        return NULL;
    }
    return neuron->weights;
}

float pl_softai_neuro_neuron_bias(const pl_softai_neuro_neuron *neuron)
{
    if (neuron == NULL) {
        return 0.0f;
    }
    return neuron->bias;
}

pl_softai_neuro_activation pl_softai_neuro_neuron_activation(
    const pl_softai_neuro_neuron *neuron)
{
    pl_softai_neuro_activation empty;
    empty.id = NULL;
    empty.apply = NULL;
    empty.derivative = NULL;
    empty.ctx = NULL;
    if (neuron == NULL) {
        return empty;
    }
    return neuron->activation;
}

int pl_softai_neuro_neuron_net(
    const pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float *out_h)
{
    if (neuron == NULL || inputs == NULL || out_h == NULL
        || input_count != neuron->input_count) {
        return 1;
    }
    *out_h = neuron->bias + neuron->dot.apply(neuron->weights, inputs, input_count);
    return 0;
}
