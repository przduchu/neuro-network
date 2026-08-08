#include <pl/softai/neuro/gpu/gpu_strategy.h>

/**
 * Abstract Factory (GoF): create the best GPU Strategy for this process/host.
 * Order: try CUDA Factory Method, else none Factory Method.
 * No flip-flags — selection is by which factory returns a usable Strategy.
 */
const pl_softai_neuro_gpu_strategy *pl_softai_neuro_gpu_strategy_create_auto(void)
{
    const pl_softai_neuro_gpu_strategy *cuda_strategy =
        pl_softai_neuro_gpu_strategy_try_create_cuda();
    if (cuda_strategy != NULL && cuda_strategy->info.available) {
        return cuda_strategy;
    }
    return pl_softai_neuro_gpu_strategy_create_none();
}
