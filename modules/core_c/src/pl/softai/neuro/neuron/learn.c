#include <pl/softai/neuro/neuron/learn.h>

int pl_softai_neuro_neuron_learn(
    pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float target,
    float learning_rate,
    pl_softai_neuro_learn_rule rule)
{
    if (rule.apply == NULL) {
        return 1;
    }

    return rule.apply(
        neuron,
        inputs,
        input_count,
        target,
        learning_rate,
        rule.ctx);
}

int pl_softai_neuro_neuron_learn_perceptron(
    pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float target,
    float learning_rate)
{
    return pl_softai_neuro_neuron_learn(
        neuron,
        inputs,
        input_count,
        target,
        learning_rate,
        pl_softai_neuro_learn_rule_perceptron());
}

int pl_softai_neuro_neuron_learn_delta(
    pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float target,
    float learning_rate)
{
    return pl_softai_neuro_neuron_learn(
        neuron,
        inputs,
        input_count,
        target,
        learning_rate,
        pl_softai_neuro_learn_rule_delta());
}
