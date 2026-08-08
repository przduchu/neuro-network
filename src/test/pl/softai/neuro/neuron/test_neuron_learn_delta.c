#include <math.h>

#include <pl/softai/neuro/neuron/learn.h>
#include <pl/softai/neuro/neuron/neuron.h>
#include <pl/softai/neuro/support/test_assert.h>

static void test_delta_moves_toward_target(void)
{
    const float w[1] = {0.0f};
    const float x[1] = {1.0f};
    pl_softai_neuro_neuron *neuron;
    float before;
    float after;

    neuron = pl_softai_neuro_neuron_create_sigmoid(1, w, 0.0f);
    pl_softai_neuro_test_expect("create_sigmoid != NULL", neuron != NULL);
    if (neuron == NULL) {
        return;
    }

    before = pl_softai_neuro_neuron_forward(neuron, x, 1);
    pl_softai_neuro_test_expect_float_near("sigmoid(0) before", before, 0.5f, 1e-6f);

    pl_softai_neuro_test_expect(
        "learn_delta rc==0",
        pl_softai_neuro_neuron_learn_delta(neuron, x, 1, 1.0f, 0.5f) == 0);

    after = pl_softai_neuro_neuron_forward(neuron, x, 1);
    pl_softai_neuro_test_expect("delta moves toward 1", after > before);

    pl_softai_neuro_neuron_destroy(neuron);
}

static void test_delta_reduces_squared_error_over_epochs(void)
{
    const float w[1] = {0.0f};
    const float x[1] = {1.0f};
    const float target = 1.0f;
    pl_softai_neuro_neuron *neuron;
    float y0;
    float y1;
    float err0;
    float err1;
    int i;

    neuron = pl_softai_neuro_neuron_create_sigmoid(1, w, 0.0f);
    pl_softai_neuro_test_expect("create_sigmoid epochs != NULL", neuron != NULL);
    if (neuron == NULL) {
        return;
    }

    y0 = pl_softai_neuro_neuron_forward(neuron, x, 1);
    err0 = (target - y0) * (target - y0);

    for (i = 0; i < 20; ++i) {
        if (pl_softai_neuro_neuron_learn_delta(neuron, x, 1, target, 0.5f) != 0) {
            pl_softai_neuro_test_expect("delta epochs rc==0", 0);
            pl_softai_neuro_neuron_destroy(neuron);
            return;
        }
    }
    pl_softai_neuro_test_expect("delta epochs rc==0", 1);

    y1 = pl_softai_neuro_neuron_forward(neuron, x, 1);
    err1 = (target - y1) * (target - y1);

    pl_softai_neuro_test_expect("squared error decreased", err1 < err0);
    pl_softai_neuro_test_expect("output closer to 1", fabsf(target - y1) < fabsf(target - y0));

    pl_softai_neuro_neuron_destroy(neuron);
}

static void test_delta_moves_toward_zero(void)
{
    const float w[1] = {2.0f};
    const float x[1] = {1.0f};
    pl_softai_neuro_neuron *neuron;
    float before;
    float after;

    neuron = pl_softai_neuro_neuron_create_sigmoid(1, w, 0.0f);
    pl_softai_neuro_test_expect("create_sigmoid toward0 != NULL", neuron != NULL);
    if (neuron == NULL) {
        return;
    }

    before = pl_softai_neuro_neuron_forward(neuron, x, 1);
    pl_softai_neuro_test_expect("before > 0.5", before > 0.5f);

    pl_softai_neuro_test_expect(
        "learn_delta toward 0 rc==0",
        pl_softai_neuro_neuron_learn_delta(neuron, x, 1, 0.0f, 0.5f) == 0);

    after = pl_softai_neuro_neuron_forward(neuron, x, 1);
    pl_softai_neuro_test_expect("delta moves toward 0", after < before);

    pl_softai_neuro_neuron_destroy(neuron);
}

static void test_delta_rejects_invalid_args(void)
{
    const float w[1] = {1.0f};
    const float x[1] = {1.0f};
    pl_softai_neuro_neuron *neuron;

    neuron = pl_softai_neuro_neuron_create_sigmoid(1, w, 0.0f);
    pl_softai_neuro_test_expect("create for invalid-args != NULL", neuron != NULL);
    if (neuron == NULL) {
        return;
    }

    pl_softai_neuro_test_expect(
        "NULL neuron -> error",
        pl_softai_neuro_neuron_learn_delta(NULL, x, 1, 1.0f, 0.1f) != 0);
    pl_softai_neuro_test_expect(
        "NULL inputs -> error",
        pl_softai_neuro_neuron_learn_delta(neuron, NULL, 1, 1.0f, 0.1f) != 0);
    pl_softai_neuro_test_expect(
        "wrong input_count -> error",
        pl_softai_neuro_neuron_learn_delta(neuron, x, 3, 1.0f, 0.1f) != 0);

    pl_softai_neuro_neuron_destroy(neuron);
}

int main(void)
{
    test_delta_moves_toward_target();
    test_delta_reduces_squared_error_over_epochs();
    test_delta_moves_toward_zero();
    test_delta_rejects_invalid_args();
    return pl_softai_neuro_test_summary("test_neuron_learn_delta");
}
