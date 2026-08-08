#include <stddef.h>

#include <pl/softai/neuro/neuron/activation.h>

float pl_softai_neuro_activation_step(float h, void *ctx)
{
    (void)ctx;
    return (h >= 0.0f) ? 1.0f : 0.0f;
}

pl_softai_neuro_activation pl_softai_neuro_activation_strategy_step(void)
{
    pl_softai_neuro_activation strategy;
    strategy.id = "step";
    strategy.apply = pl_softai_neuro_activation_step;
    strategy.derivative = NULL; /* non-differentiable */
    strategy.ctx = NULL;
    return strategy;
}
