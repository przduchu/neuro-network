#include <pl/softai/neuro/neuron/neuron.h>

pl_softai_neuro_neuron *pl_softai_neuro_neuron_create_step(
    size_t input_count,
    const float *weights,
    float bias)
{
    return pl_softai_neuro_neuron_create(
        input_count,
        weights,
        bias,
        pl_softai_neuro_activation_strategy_step());
}

pl_softai_neuro_neuron *pl_softai_neuro_neuron_create_sigmoid(
    size_t input_count,
    const float *weights,
    float bias)
{
    return pl_softai_neuro_neuron_create(
        input_count,
        weights,
        bias,
        pl_softai_neuro_activation_strategy_sigmoid());
}

pl_softai_neuro_neuron *pl_softai_neuro_neuron_create_tanh(
    size_t input_count,
    const float *weights,
    float bias)
{
    return pl_softai_neuro_neuron_create(
        input_count,
        weights,
        bias,
        pl_softai_neuro_activation_strategy_tanh());
}

pl_softai_neuro_neuron *pl_softai_neuro_neuron_create_relu(
    size_t input_count,
    const float *weights,
    float bias)
{
    return pl_softai_neuro_neuron_create(
        input_count,
        weights,
        bias,
        pl_softai_neuro_activation_strategy_relu());
}
