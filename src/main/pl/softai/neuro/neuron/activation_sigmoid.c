#include <math.h>
#include <stddef.h>

#include <pl/softai/neuro/neuron/activation.h>

float pl_softai_neuro_activation_sigmoid(float h, void *ctx)
{
    (void)ctx;
    return 1.0f / (1.0f + expf(-h));
}

float pl_softai_neuro_activation_deriv_sigmoid(float y, float h, void *ctx)
{
    (void)h;
    (void)ctx;
    return y * (1.0f - y);
}

pl_softai_neuro_activation pl_softai_neuro_activation_strategy_sigmoid(void)
{
    pl_softai_neuro_activation strategy;
    strategy.id = "sigmoid";
    strategy.apply = pl_softai_neuro_activation_sigmoid;
    strategy.derivative = pl_softai_neuro_activation_deriv_sigmoid;
    strategy.ctx = NULL;
    return strategy;
}
