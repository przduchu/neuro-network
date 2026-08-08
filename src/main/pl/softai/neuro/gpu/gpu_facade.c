#include <pl/softai/neuro/gpu/gpu_backend.h>
#include <pl/softai/neuro/gpu/gpu_strategy.h>

/**
 * Facade (GoF): stable public API over Strategy + Abstract Factory.
 * Also adapts Strategy -> legacy backend view for callers.
 */
static pl_softai_neuro_gpu_backend g_backend_view;
static const pl_softai_neuro_gpu_strategy *g_strategy = NULL;

static int facade_dense_forward_adapt(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    const float *inputs,
    float *outputs)
{
    const pl_softai_neuro_gpu_strategy *strategy =
        pl_softai_neuro_gpu_strategy_create_auto();
    return strategy->dense_forward(
        strategy,
        input_count,
        neuron_count,
        weights_row_major,
        biases,
        inputs,
        outputs);
}

const pl_softai_neuro_gpu_backend *pl_softai_neuro_gpu_backend_auto(void)
{
    g_strategy = pl_softai_neuro_gpu_strategy_create_auto();
    g_backend_view.info = g_strategy->info;
    g_backend_view.dense_forward = facade_dense_forward_adapt;
    return &g_backend_view;
}

void pl_softai_neuro_gpu_probe(pl_softai_neuro_gpu_device_info *out)
{
    const pl_softai_neuro_gpu_strategy *strategy =
        pl_softai_neuro_gpu_strategy_create_auto();
    if (out == NULL) {
        return;
    }
    *out = strategy->info;
}

int pl_softai_neuro_gpu_is_available(void)
{
    return pl_softai_neuro_gpu_strategy_create_auto()->info.available;
}

int pl_softai_neuro_gpu_dense_forward(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    const float *inputs,
    float *outputs)
{
    const pl_softai_neuro_gpu_strategy *strategy =
        pl_softai_neuro_gpu_strategy_create_auto();
    return strategy->dense_forward(
        strategy,
        input_count,
        neuron_count,
        weights_row_major,
        biases,
        inputs,
        outputs);
}
