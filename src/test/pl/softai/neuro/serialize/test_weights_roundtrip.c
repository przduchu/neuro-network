#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <pl/softai/neuro/layer/layer.h>
#include <pl/softai/neuro/mlp/mlp.h>
#include <pl/softai/neuro/neuron/neuron.h>
#include <pl/softai/neuro/serialize/weights.h>
#include <pl/softai/neuro/support/test_assert.h>

int main(void)
{
    size_t sizes[3] = {2, 3, 1};
    pl_softai_neuro_mlp *a;
    pl_softai_neuro_mlp *b;
    const float x[2] = {0.3f, 0.7f};
    float ya = 0.f;
    float yb = 0.f;
    const char *path = "test_roundtrip.weights";

    a = pl_softai_neuro_mlp_create_sigmoid(sizes, 3, 99U);
    pl_softai_neuro_test_expect("create a", a != NULL);
    if (a == NULL) {
        return pl_softai_neuro_test_summary("test_weights_roundtrip");
    }

    pl_softai_neuro_test_expect(
        "save", pl_softai_neuro_mlp_save_weights(a, path) == 0);
    b = pl_softai_neuro_mlp_load_weights(path);
    pl_softai_neuro_test_expect("load", b != NULL);
    if (b == NULL) {
        pl_softai_neuro_mlp_destroy(a);
        return pl_softai_neuro_test_summary("test_weights_roundtrip");
    }

    pl_softai_neuro_mlp_forward(a, x, 2, &ya, 1);
    pl_softai_neuro_mlp_forward(b, x, 2, &yb, 1);
    pl_softai_neuro_test_expect_float_near("roundtrip forward", ya, yb, 1e-5f);
    pl_softai_neuro_test_expect(
        "restored activation id",
        strcmp(
            pl_softai_neuro_neuron_activation(
                pl_softai_neuro_layer_neuron_at_const(
                    pl_softai_neuro_mlp_layer_at(b, 0), 0))
                .id,
            "sigmoid")
            == 0);

    pl_softai_neuro_mlp_destroy(a);
    pl_softai_neuro_mlp_destroy(b);
    remove(path);

    /* Issue #4: mixed activations (relu hidden + sigmoid output, create_relu
     * ABI 1.4) must round-trip through the V2 format like homogeneous nets. */
    {
        size_t sizes_r[4] = {3, 4, 2, 1};
        const float xr[3] = {0.3f, -0.7f, 0.9f};
        const char *path_r = "test_roundtrip_relu.weights";
        pl_softai_neuro_mlp *ra;
        pl_softai_neuro_mlp *rb;
        float yra = 0.f;
        float yrb = 0.f;

        ra = pl_softai_neuro_mlp_create_relu_sigmoid(sizes_r, 4, 7U);
        pl_softai_neuro_test_expect("relu create", ra != NULL);
        if (ra != NULL) {
            pl_softai_neuro_test_expect(
                "relu save", pl_softai_neuro_mlp_save_weights(ra, path_r) == 0);
            rb = pl_softai_neuro_mlp_load_weights(path_r);
            pl_softai_neuro_test_expect("relu load (mixed activations)", rb != NULL);
            if (rb != NULL) {
                pl_softai_neuro_mlp_forward(ra, xr, 3, &yra, 1);
                pl_softai_neuro_mlp_forward(rb, xr, 3, &yrb, 1);
                pl_softai_neuro_test_expect_float_near(
                    "relu roundtrip forward", yra, yrb, 1e-5f);
                pl_softai_neuro_test_expect(
                    "relu hidden activation id",
                    strcmp(pl_softai_neuro_neuron_activation(
                               pl_softai_neuro_layer_neuron_at_const(
                                   pl_softai_neuro_mlp_layer_at(rb, 0), 0)).id,
                           "relu") == 0);
                pl_softai_neuro_test_expect(
                    "relu output activation id",
                    strcmp(pl_softai_neuro_neuron_activation(
                               pl_softai_neuro_layer_neuron_at_const(
                                   pl_softai_neuro_mlp_layer_at(rb, 2), 0)).id,
                           "sigmoid") == 0);
                pl_softai_neuro_mlp_destroy(rb);
            }
            pl_softai_neuro_mlp_destroy(ra);
            remove(path_r);
        }
    }
    return pl_softai_neuro_test_summary("test_weights_roundtrip");
}
