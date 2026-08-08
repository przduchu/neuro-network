#include <pl/softai/neuro/neuron/learn.h>
#include <pl/softai/neuro/neuron/neuron.h>
#include <pl/softai/neuro/support/test_assert.h>

static int train_epochs_perceptron(
    pl_softai_neuro_neuron *neuron,
    const float *const *inputs,
    const float *targets,
    size_t sample_count,
    size_t input_count,
    float lr,
    int epochs)
{
    int epoch;
    size_t s;

    for (epoch = 0; epoch < epochs; ++epoch) {
        for (s = 0; s < sample_count; ++s) {
            if (pl_softai_neuro_neuron_learn_perceptron(
                    neuron, inputs[s], input_count, targets[s], lr) != 0) {
                return 1;
            }
        }
    }
    return 0;
}

static void test_perceptron_learns_and(void)
{
    const float init_w[2] = {0.0f, 0.0f};
    const float x00[2] = {0.0f, 0.0f};
    const float x01[2] = {0.0f, 1.0f};
    const float x10[2] = {1.0f, 0.0f};
    const float x11[2] = {1.0f, 1.0f};
    const float *inputs[4];
    const float targets[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    pl_softai_neuro_neuron *neuron;

    inputs[0] = x00;
    inputs[1] = x01;
    inputs[2] = x10;
    inputs[3] = x11;

    neuron = pl_softai_neuro_neuron_create_step(2, init_w, 0.0f);
    pl_softai_neuro_test_expect("create_step AND != NULL", neuron != NULL);
    if (neuron == NULL) {
        return;
    }

    pl_softai_neuro_test_expect(
        "train AND epochs rc==0",
        train_epochs_perceptron(neuron, inputs, targets, 4, 2, 0.1f, 50) == 0);

    pl_softai_neuro_test_expect_float_eq(
        "AND(0,0)", pl_softai_neuro_neuron_forward(neuron, x00, 2), 0.0f);
    pl_softai_neuro_test_expect_float_eq(
        "AND(0,1)", pl_softai_neuro_neuron_forward(neuron, x01, 2), 0.0f);
    pl_softai_neuro_test_expect_float_eq(
        "AND(1,0)", pl_softai_neuro_neuron_forward(neuron, x10, 2), 0.0f);
    pl_softai_neuro_test_expect_float_eq(
        "AND(1,1)", pl_softai_neuro_neuron_forward(neuron, x11, 2), 1.0f);

    pl_softai_neuro_neuron_destroy(neuron);
}

static void test_perceptron_learns_or(void)
{
    const float init_w[2] = {0.0f, 0.0f};
    const float x00[2] = {0.0f, 0.0f};
    const float x01[2] = {0.0f, 1.0f};
    const float x10[2] = {1.0f, 0.0f};
    const float x11[2] = {1.0f, 1.0f};
    const float *inputs[4];
    const float targets[4] = {0.0f, 1.0f, 1.0f, 1.0f};
    pl_softai_neuro_neuron *neuron;

    inputs[0] = x00;
    inputs[1] = x01;
    inputs[2] = x10;
    inputs[3] = x11;

    neuron = pl_softai_neuro_neuron_create_step(2, init_w, 0.0f);
    pl_softai_neuro_test_expect("create_step OR != NULL", neuron != NULL);
    if (neuron == NULL) {
        return;
    }

    pl_softai_neuro_test_expect(
        "train OR epochs rc==0",
        train_epochs_perceptron(neuron, inputs, targets, 4, 2, 0.1f, 50) == 0);

    pl_softai_neuro_test_expect_float_eq(
        "OR(0,0)", pl_softai_neuro_neuron_forward(neuron, x00, 2), 0.0f);
    pl_softai_neuro_test_expect_float_eq(
        "OR(0,1)", pl_softai_neuro_neuron_forward(neuron, x01, 2), 1.0f);
    pl_softai_neuro_test_expect_float_eq(
        "OR(1,0)", pl_softai_neuro_neuron_forward(neuron, x10, 2), 1.0f);
    pl_softai_neuro_test_expect_float_eq(
        "OR(1,1)", pl_softai_neuro_neuron_forward(neuron, x11, 2), 1.0f);

    pl_softai_neuro_neuron_destroy(neuron);
}

static void test_perceptron_skips_update_when_correct(void)
{
    /* Already separates: fire only for (1,1). */
    const float weights[2] = {1.0f, 1.0f};
    const float x11[2] = {1.0f, 1.0f};
    const float x01[2] = {0.0f, 1.0f};
    pl_softai_neuro_neuron *neuron;
    float y_before;
    float y_after;

    neuron = pl_softai_neuro_neuron_create_step(2, weights, -1.5f);
    pl_softai_neuro_test_expect("create_step skip != NULL", neuron != NULL);
    if (neuron == NULL) {
        return;
    }

    y_before = pl_softai_neuro_neuron_forward(neuron, x11, 2);
    pl_softai_neuro_test_expect_float_eq("precorrect(1,1)", y_before, 1.0f);

    pl_softai_neuro_test_expect(
        "learn when already correct rc==0",
        pl_softai_neuro_neuron_learn_perceptron(neuron, x11, 2, 1.0f, 1.0f) == 0);

    y_after = pl_softai_neuro_neuron_forward(neuron, x11, 2);
    pl_softai_neuro_test_expect_float_eq("still(1,1) after no-op learn", y_after, 1.0f);
    pl_softai_neuro_test_expect_float_eq(
        "still(0,1) after no-op learn",
        pl_softai_neuro_neuron_forward(neuron, x01, 2),
        0.0f);

    pl_softai_neuro_neuron_destroy(neuron);
}

static void test_perceptron_rejects_invalid_args(void)
{
    const float w[1] = {1.0f};
    const float x[1] = {1.0f};
    pl_softai_neuro_neuron *neuron;

    neuron = pl_softai_neuro_neuron_create_step(1, w, 0.0f);
    pl_softai_neuro_test_expect("create for invalid-args != NULL", neuron != NULL);
    if (neuron == NULL) {
        return;
    }

    pl_softai_neuro_test_expect(
        "NULL neuron -> error",
        pl_softai_neuro_neuron_learn_perceptron(NULL, x, 1, 1.0f, 0.1f) != 0);
    pl_softai_neuro_test_expect(
        "NULL inputs -> error",
        pl_softai_neuro_neuron_learn_perceptron(neuron, NULL, 1, 1.0f, 0.1f) != 0);
    pl_softai_neuro_test_expect(
        "wrong input_count -> error",
        pl_softai_neuro_neuron_learn_perceptron(neuron, x, 2, 1.0f, 0.1f) != 0);

    pl_softai_neuro_neuron_destroy(neuron);
}

int main(void)
{
    test_perceptron_learns_and();
    test_perceptron_learns_or();
    test_perceptron_skips_update_when_correct();
    test_perceptron_rejects_invalid_args();
    return pl_softai_neuro_test_summary("test_neuron_learn_perceptron");
}
