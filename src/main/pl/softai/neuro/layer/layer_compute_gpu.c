#include <stdlib.h>

#include <pl/softai/neuro/gpu/gpu_strategy.h>
#include <pl/softai/neuro/layer/layer.h>
#include <pl/softai/neuro/layer/layer_compute.h>
#include <pl/softai/neuro/neuron/neuron.h>

/**
 * Bridge implementor: GPU dense linear (Strategy) + host Activation Strategy.
 * Activation stays on host — CUDA kernel must not hardcode g(·).
 */
static int gpu_forward(
    const pl_softai_neuro_layer_compute *self,
    const pl_softai_neuro_layer *layer,
    const float *inputs,
    size_t input_count,
    float *outputs,
    size_t output_capacity)
{
    size_t i;
    size_t k;
    size_t n_in;
    size_t n_out;
    float *weights;
    float *biases;
    float *nets;
    const pl_softai_neuro_gpu_strategy *gpu;
    int rc;

    (void)self;
    if (layer == NULL || inputs == NULL || outputs == NULL) {
        return 1;
    }
    n_in = pl_softai_neuro_layer_input_count(layer);
    n_out = pl_softai_neuro_layer_neuron_count(layer);
    if (input_count != n_in || n_out == 0U || output_capacity < n_out) {
        return 1;
    }

    gpu = pl_softai_neuro_gpu_strategy_create_auto();
    if (gpu == NULL || !gpu->info.available || gpu->dense_forward == NULL) {
        return 1;
    }

    weights = (float *)malloc(n_out * n_in * sizeof(float));
    biases = (float *)malloc(n_out * sizeof(float));
    nets = (float *)malloc(n_out * sizeof(float));
    if (weights == NULL || biases == NULL || nets == NULL) {
        free(weights);
        free(biases);
        free(nets);
        return 1;
    }

    for (i = 0; i < n_out; ++i) {
        const pl_softai_neuro_neuron *neuron =
            pl_softai_neuro_layer_neuron_at_const(layer, i);
        const float *w = pl_softai_neuro_neuron_weights(neuron);
        biases[i] = pl_softai_neuro_neuron_bias(neuron);
        for (k = 0; k < n_in; ++k) {
            weights[i * n_in + k] = w[k];
        }
    }

    rc = gpu->dense_forward(
        gpu, n_in, n_out, weights, biases, inputs, nets);
    if (rc == 0) {
        for (i = 0; i < n_out; ++i) {
            const pl_softai_neuro_neuron *neuron =
                pl_softai_neuro_layer_neuron_at_const(layer, i);
            pl_softai_neuro_activation act =
                pl_softai_neuro_neuron_activation(neuron);
            outputs[i] = act.apply(nets[i], act.ctx);
        }
    }

    free(weights);
    free(biases);
    free(nets);
    return rc == 0 ? 0 : 1;
}

static const pl_softai_neuro_layer_compute g_gpu_compute = {
    "gpu",
    gpu_forward,
};

const pl_softai_neuro_layer_compute *pl_softai_neuro_layer_compute_try_create_gpu(void)
{
    const pl_softai_neuro_gpu_strategy *gpu =
        pl_softai_neuro_gpu_strategy_create_auto();
    if (gpu != NULL && gpu->info.available) {
        return &g_gpu_compute;
    }
    return NULL;
}
