#include <pl/softai/neuro/gpu/gpu_strategy.h>

/**
 * Factory Method stand-in when CUDA translation unit is not linked.
 * Abstract Factory treats NULL as "use none strategy".
 */
const pl_softai_neuro_gpu_strategy *pl_softai_neuro_gpu_strategy_try_create_cuda(void)
{
    return NULL;
}
