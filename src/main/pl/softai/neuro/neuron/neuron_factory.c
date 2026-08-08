#include <string.h>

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

typedef struct pl_softai_neuro_neuron_factory_entry {
    const char *id;
    pl_softai_neuro_neuron_factory_fn factory;
} pl_softai_neuro_neuron_factory_entry;

/** Factory Method registry (Open/Closed: add a row, not a switch in callers). */
static const pl_softai_neuro_neuron_factory_entry g_neuron_factories[] = {
    {"step", pl_softai_neuro_neuron_create_step},
    {"sigmoid", pl_softai_neuro_neuron_create_sigmoid},
    {"tanh", pl_softai_neuro_neuron_create_tanh},
    {"relu", pl_softai_neuro_neuron_create_relu},
};

pl_softai_neuro_neuron_factory_fn pl_softai_neuro_neuron_factory_for_activation_id(
    const char *id)
{
    size_t i;
    if (id == NULL) {
        return NULL;
    }
    for (i = 0; i < sizeof(g_neuron_factories) / sizeof(g_neuron_factories[0]); ++i) {
        if (strcmp(g_neuron_factories[i].id, id) == 0) {
            return g_neuron_factories[i].factory;
        }
    }
    return NULL;
}
