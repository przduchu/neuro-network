#include <string.h>

#include <pl/softai/neuro/layer/layer.h>
#include <pl/softai/neuro/layer/layer_compute.h>
#include <pl/softai/neuro/support/test_assert.h>

int main(void)
{
    const pl_softai_neuro_layer_compute *cpu;
    const pl_softai_neuro_layer_compute *auto_compute;
    const float weights[2] = {1.0f, -1.0f};
    const float biases[1] = {0.0f};
    const float x[2] = {0.5f, 0.25f};
    float out_cpu = 0.f;
    float out_auto = 0.f;
    pl_softai_neuro_layer *layer_cpu;
    pl_softai_neuro_layer *layer_auto;

    cpu = pl_softai_neuro_layer_compute_create_cpu();
    auto_compute = pl_softai_neuro_layer_compute_create_auto();

    pl_softai_neuro_test_expect("cpu compute != NULL", cpu != NULL);
    pl_softai_neuro_test_expect("auto compute != NULL", auto_compute != NULL);
    pl_softai_neuro_test_expect("cpu id", strcmp(cpu->id, "cpu") == 0);
    pl_softai_neuro_test_expect(
        "auto id cpu|gpu",
        strcmp(auto_compute->id, "cpu") == 0
            || strcmp(auto_compute->id, "gpu") == 0);

    if (pl_softai_neuro_layer_compute_try_create_gpu() == NULL) {
        pl_softai_neuro_test_expect(
            "auto falls back to cpu without gpu",
            auto_compute == cpu);
    } else {
        pl_softai_neuro_test_expect(
            "auto prefers gpu when available",
            strcmp(auto_compute->id, "gpu") == 0);
    }

    layer_cpu = pl_softai_neuro_layer_create_dense_with_compute(
        2, 1, weights, biases, pl_softai_neuro_neuron_create_sigmoid, cpu);
    layer_auto = pl_softai_neuro_layer_create_dense_with_compute(
        2,
        1,
        weights,
        biases,
        pl_softai_neuro_neuron_create_sigmoid,
        auto_compute);

    pl_softai_neuro_test_expect("layer_cpu", layer_cpu != NULL);
    pl_softai_neuro_test_expect("layer_auto", layer_auto != NULL);
    if (layer_cpu == NULL || layer_auto == NULL) {
        pl_softai_neuro_layer_destroy(layer_cpu);
        pl_softai_neuro_layer_destroy(layer_auto);
        return pl_softai_neuro_test_summary("test_layer_compute_factory");
    }

    pl_softai_neuro_test_expect(
        "cpu forward",
        pl_softai_neuro_layer_forward(layer_cpu, x, 2, &out_cpu, 1) == 0);
    pl_softai_neuro_test_expect(
        "auto forward",
        pl_softai_neuro_layer_forward(layer_auto, x, 2, &out_auto, 1) == 0);
    pl_softai_neuro_test_expect_float_near("cpu~auto activated", out_cpu, out_auto, 1e-4f);

    pl_softai_neuro_layer_destroy(layer_cpu);
    pl_softai_neuro_layer_destroy(layer_auto);
    return pl_softai_neuro_test_summary("test_layer_compute_factory");
}
