#include <pl/softai/neuro/layer/layer.h>
#include <pl/softai/neuro/layer/layer_compute.h>
#include <pl/softai/neuro/neuron/neuron.h>

static int cpu_forward(
    const pl_softai_neuro_layer_compute *self,
    const pl_softai_neuro_layer *layer,
    const float *inputs,
    size_t input_count,
    float *outputs,
    size_t output_capacity)
{
    size_t i;
    size_t n;

    (void)self;
    if (layer == NULL || inputs == NULL || outputs == NULL) {
        return 1;
    }
    if (input_count != pl_softai_neuro_layer_input_count(layer)) {
        return 1;
    }
    n = pl_softai_neuro_layer_neuron_count(layer);
    if (n == 0U || output_capacity < n) {
        return 1;
    }

    for (i = 0; i < n; ++i) {
        const pl_softai_neuro_neuron *neuron =
            pl_softai_neuro_layer_neuron_at_const(layer, i);
        outputs[i] = pl_softai_neuro_neuron_forward(neuron, inputs, input_count);
    }
    return 0;
}

static const pl_softai_neuro_layer_compute g_cpu_compute = {
    "cpu",
    cpu_forward,
};

const pl_softai_neuro_layer_compute *pl_softai_neuro_layer_compute_create_cpu(void)
{
    return &g_cpu_compute;
}
