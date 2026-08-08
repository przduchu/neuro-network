#include <string.h>

#include <pl/softai/neuro/gpu/gpu_strategy.h>

static int none_dense_forward(
    const pl_softai_neuro_gpu_strategy *self,
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    const float *inputs,
    float *outputs)
{
    (void)self;
    if (input_count == 0U || neuron_count == 0U || weights_row_major == NULL
        || biases == NULL || inputs == NULL || outputs == NULL) {
        return 1;
    }
    return 2;
}

static pl_softai_neuro_gpu_strategy g_none_strategy;
static int g_none_ready = 0;

const pl_softai_neuro_gpu_strategy *pl_softai_neuro_gpu_strategy_create_none(void)
{
    if (!g_none_ready) {
        memset(&g_none_strategy, 0, sizeof(g_none_strategy));
        g_none_strategy.info.available = 0;
        g_none_strategy.info.device_index = -1;
        g_none_strategy.info.device_count = 0;
        g_none_strategy.info.recommended_threads = 0;
        strncpy(g_none_strategy.info.name, "none", sizeof(g_none_strategy.info.name) - 1U);
        strncpy(
            g_none_strategy.info.backend_id,
            "none",
            sizeof(g_none_strategy.info.backend_id) - 1U);
        g_none_strategy.dense_forward = none_dense_forward;
        g_none_ready = 1;
    }
    return &g_none_strategy;
}
