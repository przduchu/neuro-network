#include <stddef.h>
#include <stdlib.h>

#include <pl/softai/neuro/neuron/learn.h>

int pl_softai_neuro_learn_delta(
    pl_softai_neuro_neuron *neuron,
    const float *inputs,
    size_t input_count,
    float target,
    float learning_rate,
    void *ctx)
{
    float output;
    float error;
    float *deltas;
    size_t i;
    int rc;

    (void)ctx;

    if (neuron == NULL || inputs == NULL
        || input_count != pl_softai_neuro_neuron_input_count(neuron)) {
        return 1;
    }

    output = pl_softai_neuro_neuron_forward(neuron, inputs, input_count);
    error = target - output;

    deltas = (float *)malloc(input_count * sizeof(float));
    if (deltas == NULL) {
        return 1;
    }

    for (i = 0; i < input_count; ++i) {
        deltas[i] = learning_rate * error * inputs[i];
    }

    rc = pl_softai_neuro_neuron_adjust(
        neuron,
        deltas,
        learning_rate * error);
    free(deltas);
    return rc;
}

pl_softai_neuro_learn_rule pl_softai_neuro_learn_rule_delta(void)
{
    pl_softai_neuro_learn_rule rule;
    rule.apply = pl_softai_neuro_learn_delta;
    rule.ctx = NULL;
    return rule;
}
