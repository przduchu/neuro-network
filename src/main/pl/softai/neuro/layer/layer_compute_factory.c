#include <pl/softai/neuro/layer/layer_compute.h>

/**
 * Abstract Factory (GoF): pick layer Bridge implementor for this host.
 * Prefer GPU when Factory Method yields a usable Strategy; else CPU.
 */
const pl_softai_neuro_layer_compute *pl_softai_neuro_layer_compute_create_auto(void)
{
    const pl_softai_neuro_layer_compute *gpu =
        pl_softai_neuro_layer_compute_try_create_gpu();
    if (gpu != NULL) {
        return gpu;
    }
    return pl_softai_neuro_layer_compute_create_cpu();
}
