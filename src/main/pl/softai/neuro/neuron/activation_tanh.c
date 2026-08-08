#include <math.h>
#include <stddef.h>

#include <pl/softai/neuro/neuron/activation.h>

float pl_softai_neuro_activation_tanh(float h, void *ctx)
{
    (void)ctx;
    return tanhf(h);
}

float pl_softai_neuro_activation_deriv_tanh(float y, float h, void *ctx)
{
    (void)h;
    (void)ctx;
    return 1.0f - (y * y);
}

pl_softai_neuro_activation pl_softai_neuro_activation_strategy_tanh(void)
{
    pl_softai_neuro_activation strategy;
    strategy.id = "tanh";
    strategy.apply = pl_softai_neuro_activation_tanh;
    strategy.derivative = pl_softai_neuro_activation_deriv_tanh;
    strategy.ctx = NULL;
    return strategy;
}
