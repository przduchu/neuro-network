#include <stddef.h>

#include <pl/softai/neuro/neuron/activation.h>

float pl_softai_neuro_activation_relu(float h, void *ctx)
{
    (void)ctx;
    return (h > 0.0f) ? h : 0.0f;
}

float pl_softai_neuro_activation_deriv_relu(float y, float h, void *ctx)
{
    (void)y;
    (void)ctx;
    return (h > 0.0f) ? 1.0f : 0.0f;
}

pl_softai_neuro_activation pl_softai_neuro_activation_strategy_relu(void)
{
    pl_softai_neuro_activation strategy;
    strategy.id = "relu";
    strategy.apply = pl_softai_neuro_activation_relu;
    strategy.derivative = pl_softai_neuro_activation_deriv_relu;
    strategy.ctx = NULL;
    return strategy;
}
