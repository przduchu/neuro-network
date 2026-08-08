#include <string.h>

#include <pl/softai/neuro/layer/layer.h>
#include <pl/softai/neuro/neuron/neuron.h>
#include <pl/softai/neuro/support/test_assert.h>

static void test_layer_forward_two_neurons(void)
{
    /*
     * Neuron0: step, w=(1,1), b=-1.5  -> AND-like
     * Neuron1: step, w=(1,1), b=-0.5  -> OR-like
     */
    const float weights[4] = {
        1.0f, 1.0f,
        1.0f, 1.0f
    };
    const float biases[2] = {-1.5f, -0.5f};
    const float x00[2] = {0.0f, 0.0f};
    const float x01[2] = {0.0f, 1.0f};
    const float x11[2] = {1.0f, 1.0f};
    float out[2];
    pl_softai_neuro_layer *layer;

    layer = pl_softai_neuro_layer_create_step(2, 2, weights, biases);
    pl_softai_neuro_test_expect("create_step layer != NULL", layer != NULL);
    if (layer == NULL) {
        return;
    }

    pl_softai_neuro_test_expect(
        "input_count==2", pl_softai_neuro_layer_input_count(layer) == 2U);
    pl_softai_neuro_test_expect(
        "neuron_count==2", pl_softai_neuro_layer_neuron_count(layer) == 2U);

    pl_softai_neuro_test_expect(
        "forward(0,0) rc==0",
        pl_softai_neuro_layer_forward(layer, x00, 2, out, 2) == 0);
    pl_softai_neuro_test_expect_float_eq("out0 AND(0,0)", out[0], 0.0f);
    pl_softai_neuro_test_expect_float_eq("out1 OR(0,0)", out[1], 0.0f);

    pl_softai_neuro_test_expect(
        "forward(0,1) rc==0",
        pl_softai_neuro_layer_forward(layer, x01, 2, out, 2) == 0);
    pl_softai_neuro_test_expect_float_eq("out0 AND(0,1)", out[0], 0.0f);
    pl_softai_neuro_test_expect_float_eq("out1 OR(0,1)", out[1], 1.0f);

    pl_softai_neuro_test_expect(
        "forward(1,1) rc==0",
        pl_softai_neuro_layer_forward(layer, x11, 2, out, 2) == 0);
    pl_softai_neuro_test_expect_float_eq("out0 AND(1,1)", out[0], 1.0f);
    pl_softai_neuro_test_expect_float_eq("out1 OR(1,1)", out[1], 1.0f);

    pl_softai_neuro_layer_destroy(layer);
}

static void test_layer_add_composite(void)
{
    const float w_and[2] = {1.0f, 1.0f};
    const float w_or[2] = {1.0f, 1.0f};
    const float x11[2] = {1.0f, 1.0f};
    float out[2];
    pl_softai_neuro_layer *layer;
    pl_softai_neuro_neuron *n0;
    pl_softai_neuro_neuron *n1;

    layer = pl_softai_neuro_layer_create(2, 2);
    n0 = pl_softai_neuro_neuron_create_step(2, w_and, -1.5f);
    n1 = pl_softai_neuro_neuron_create_step(2, w_or, -0.5f);

    pl_softai_neuro_test_expect("empty layer != NULL", layer != NULL);
    pl_softai_neuro_test_expect("n0 != NULL", n0 != NULL);
    pl_softai_neuro_test_expect("n1 != NULL", n1 != NULL);
    if (layer == NULL || n0 == NULL || n1 == NULL) {
        pl_softai_neuro_neuron_destroy(n0);
        pl_softai_neuro_neuron_destroy(n1);
        pl_softai_neuro_layer_destroy(layer);
        return;
    }

    pl_softai_neuro_test_expect("add n0", pl_softai_neuro_layer_add(layer, n0) == 0);
    pl_softai_neuro_test_expect("add n1", pl_softai_neuro_layer_add(layer, n1) == 0);
    pl_softai_neuro_test_expect(
        "forward after add",
        pl_softai_neuro_layer_forward(layer, x11, 2, out, 2) == 0);
    pl_softai_neuro_test_expect_float_eq("composite out0", out[0], 1.0f);
    pl_softai_neuro_test_expect_float_eq("composite out1", out[1], 1.0f);

    pl_softai_neuro_layer_destroy(layer);
}

static void test_layer_rejects_invalid(void)
{
    const float weights[2] = {1.0f, 1.0f};
    const float biases[1] = {0.0f};
    const float x[2] = {1.0f, 0.0f};
    float out[1];
    pl_softai_neuro_layer *layer;
    pl_softai_neuro_neuron *bad;

    pl_softai_neuro_test_expect(
        "create capacity 0 -> NULL",
        pl_softai_neuro_layer_create(2, 0) == NULL);

    layer = pl_softai_neuro_layer_create_step(2, 1, weights, biases);
    pl_softai_neuro_test_expect("layer for invalid != NULL", layer != NULL);
    if (layer == NULL) {
        return;
    }

    pl_softai_neuro_test_expect(
        "forward NULL inputs -> error",
        pl_softai_neuro_layer_forward(layer, NULL, 2, out, 1) != 0);
    pl_softai_neuro_test_expect(
        "forward wrong in size -> error",
        pl_softai_neuro_layer_forward(layer, x, 1, out, 1) != 0);
    pl_softai_neuro_test_expect(
        "forward small out buf -> error",
        pl_softai_neuro_layer_forward(layer, x, 2, out, 0) != 0);

    bad = pl_softai_neuro_neuron_create_step(1, weights, 0.0f);
    pl_softai_neuro_test_expect("bad neuron != NULL", bad != NULL);
    if (bad != NULL) {
        pl_softai_neuro_test_expect(
            "add mismatched input_count -> error",
            pl_softai_neuro_layer_add(layer, bad) != 0);
        pl_softai_neuro_neuron_destroy(bad);
    }

    pl_softai_neuro_layer_destroy(layer);
}

static void test_layer_sigmoid_forward(void)
{
    const float weights[1] = {0.0f};
    const float biases[1] = {0.0f};
    const float x[1] = {0.0f};
    float out[1];
    pl_softai_neuro_layer *layer;

    layer = pl_softai_neuro_layer_create_sigmoid(1, 1, weights, biases);
    pl_softai_neuro_test_expect("sigmoid layer != NULL", layer != NULL);
    if (layer == NULL) {
        return;
    }

    pl_softai_neuro_test_expect(
        "default compute is cpu",
        pl_softai_neuro_layer_get_compute(layer) != NULL
            && strcmp(pl_softai_neuro_layer_get_compute(layer)->id, "cpu") == 0);
    pl_softai_neuro_test_expect(
        "sigmoid forward rc==0",
        pl_softai_neuro_layer_forward(layer, x, 1, out, 1) == 0);
    pl_softai_neuro_test_expect_float_near("sigmoid layer out", out[0], 0.5f, 1e-6f);

    pl_softai_neuro_layer_destroy(layer);
}

static void test_layer_tanh_relu_factories(void)
{
    const float weights[1] = {0.0f};
    const float biases[1] = {0.0f};
    const float x[1] = {0.0f};
    float out[1];
    pl_softai_neuro_layer *tanh_layer;
    pl_softai_neuro_layer *relu_layer;

    tanh_layer = pl_softai_neuro_layer_create_tanh(1, 1, weights, biases);
    relu_layer = pl_softai_neuro_layer_create_relu(1, 1, weights, biases);
    pl_softai_neuro_test_expect("tanh layer", tanh_layer != NULL);
    pl_softai_neuro_test_expect("relu layer", relu_layer != NULL);
    if (tanh_layer == NULL || relu_layer == NULL) {
        pl_softai_neuro_layer_destroy(tanh_layer);
        pl_softai_neuro_layer_destroy(relu_layer);
        return;
    }

    pl_softai_neuro_layer_forward(tanh_layer, x, 1, out, 1);
    pl_softai_neuro_test_expect_float_near("tanh(0)", out[0], 0.0f, 1e-6f);
    pl_softai_neuro_layer_forward(relu_layer, x, 1, out, 1);
    pl_softai_neuro_test_expect_float_near("relu(0)", out[0], 0.0f, 1e-6f);

    pl_softai_neuro_layer_destroy(tanh_layer);
    pl_softai_neuro_layer_destroy(relu_layer);
}

int main(void)
{
    test_layer_forward_two_neurons();
    test_layer_add_composite();
    test_layer_rejects_invalid();
    test_layer_sigmoid_forward();
    test_layer_tanh_relu_factories();
    return pl_softai_neuro_test_summary("test_layer_forward");
}
