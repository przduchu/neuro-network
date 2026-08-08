#include <pl/softai/neuro/neuron/learn.h>
#include <pl/softai/neuro/neuron/neuron.h>
#include <pl/softai/neuro/support/test_assert.h>

static void test_learn_with_perceptron_strategy(void)
{
    const float init_w[2] = {0.0f, 0.0f};
    const float x11[2] = {1.0f, 1.0f};
    const float x00[2] = {0.0f, 0.0f};
    pl_softai_neuro_neuron *neuron;
    pl_softai_neuro_learn_rule rule;
    int i;

    neuron = pl_softai_neuro_neuron_create_step(2, init_w, 0.0f);
    pl_softai_neuro_test_expect("create_step != NULL", neuron != NULL);
    if (neuron == NULL) {
        return;
    }

    rule = pl_softai_neuro_learn_rule_perceptron();
    pl_softai_neuro_test_expect("perceptron rule.apply != NULL", rule.apply != NULL);

    for (i = 0; i < 40; ++i) {
        if (pl_softai_neuro_neuron_learn(neuron, x00, 2, 0.0f, 0.1f, rule) != 0
            || pl_softai_neuro_neuron_learn(neuron, x11, 2, 1.0f, 0.1f, rule) != 0) {
            pl_softai_neuro_test_expect("neuron_learn + perceptron rule epochs", 0);
            pl_softai_neuro_neuron_destroy(neuron);
            return;
        }
    }
    pl_softai_neuro_test_expect("neuron_learn + perceptron rule epochs", 1);

    pl_softai_neuro_test_expect_float_eq(
        "strategy AND-like (0,0)",
        pl_softai_neuro_neuron_forward(neuron, x00, 2),
        0.0f);
    pl_softai_neuro_test_expect_float_eq(
        "strategy AND-like (1,1)",
        pl_softai_neuro_neuron_forward(neuron, x11, 2),
        1.0f);

    pl_softai_neuro_neuron_destroy(neuron);
}

static void test_learn_with_delta_strategy(void)
{
    const float w[1] = {0.0f};
    const float x[1] = {1.0f};
    pl_softai_neuro_neuron *neuron;
    pl_softai_neuro_learn_rule rule;
    float before;
    float after;

    neuron = pl_softai_neuro_neuron_create_sigmoid(1, w, 0.0f);
    pl_softai_neuro_test_expect("create_sigmoid != NULL", neuron != NULL);
    if (neuron == NULL) {
        return;
    }

    rule = pl_softai_neuro_learn_rule_delta();
    before = pl_softai_neuro_neuron_forward(neuron, x, 1);

    pl_softai_neuro_test_expect(
        "neuron_learn + delta rule rc==0",
        pl_softai_neuro_neuron_learn(neuron, x, 1, 1.0f, 0.5f, rule) == 0);

    after = pl_softai_neuro_neuron_forward(neuron, x, 1);
    pl_softai_neuro_test_expect("delta strategy moves toward 1", after > before);

    pl_softai_neuro_neuron_destroy(neuron);
}

static void test_learn_rejects_null_rule(void)
{
    const float w[1] = {1.0f};
    const float x[1] = {1.0f};
    pl_softai_neuro_neuron *neuron;
    pl_softai_neuro_learn_rule empty;

    neuron = pl_softai_neuro_neuron_create_step(1, w, 0.0f);
    pl_softai_neuro_test_expect("create for null rule != NULL", neuron != NULL);
    if (neuron == NULL) {
        return;
    }

    empty.apply = NULL;
    empty.ctx = NULL;
    pl_softai_neuro_test_expect(
        "NULL rule.apply -> error",
        pl_softai_neuro_neuron_learn(neuron, x, 1, 1.0f, 0.1f, empty) != 0);

    pl_softai_neuro_neuron_destroy(neuron);
}

int main(void)
{
    test_learn_with_perceptron_strategy();
    test_learn_with_delta_strategy();
    test_learn_rejects_null_rule();
    return pl_softai_neuro_test_summary("test_neuron_learn_command");
}
