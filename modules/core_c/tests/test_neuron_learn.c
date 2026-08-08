#include <stdio.h>
#include <stdlib.h>

#include <pl/softai/neuro/neuron/learn.h>
#include <pl/softai/neuro/neuron/neuron.h>

static int failures = 0;

static void expect_float(const char *name, float got, float expected)
{
    if (got != expected) {
        fprintf(stderr, "FAIL %s: got %g expected %g\n", name, got, expected);
        ++failures;
    } else {
        printf("OK   %s: %g\n", name, got);
    }
}

/*
 * Train a step neuron on AND with the perceptron rule.
 * Targets: (0,0)->0, (0,1)->0, (1,0)->0, (1,1)->1
 */
int main(void)
{
    const float init_w[2] = {0.0f, 0.0f};
    pl_softai_neuro_neuron *neuron;
    const float x00[2] = {0.0f, 0.0f};
    const float x01[2] = {0.0f, 1.0f};
    const float x10[2] = {1.0f, 0.0f};
    const float x11[2] = {1.0f, 1.0f};
    const float lr = 0.1f;
    int epoch;
    int ok;

    neuron = pl_softai_neuro_neuron_create_step(2, init_w, 0.0f);
    if (neuron == NULL) {
        fprintf(stderr, "FAIL create_step returned NULL\n");
        return 1;
    }

    for (epoch = 0; epoch < 50; ++epoch) {
        if (pl_softai_neuro_neuron_learn_perceptron(neuron, x00, 2, 0.0f, lr) != 0
            || pl_softai_neuro_neuron_learn_perceptron(neuron, x01, 2, 0.0f, lr) != 0
            || pl_softai_neuro_neuron_learn_perceptron(neuron, x10, 2, 0.0f, lr) != 0
            || pl_softai_neuro_neuron_learn_perceptron(neuron, x11, 2, 1.0f, lr) != 0) {
            fprintf(stderr, "FAIL learn_perceptron returned error\n");
            pl_softai_neuro_neuron_destroy(neuron);
            return 1;
        }
    }

    expect_float("AND(0,0)", pl_softai_neuro_neuron_forward(neuron, x00, 2), 0.0f);
    expect_float("AND(0,1)", pl_softai_neuro_neuron_forward(neuron, x01, 2), 0.0f);
    expect_float("AND(1,0)", pl_softai_neuro_neuron_forward(neuron, x10, 2), 0.0f);
    expect_float("AND(1,1)", pl_softai_neuro_neuron_forward(neuron, x11, 2), 1.0f);

    /* One delta step on sigmoid: output should move toward target. */
    {
        const float w1[1] = {0.0f};
        const float xin[1] = {1.0f};
        pl_softai_neuro_neuron *sig;
        float before;
        float after;

        sig = pl_softai_neuro_neuron_create_sigmoid(1, w1, 0.0f);
        if (sig == NULL) {
            fprintf(stderr, "FAIL create_sigmoid returned NULL\n");
            pl_softai_neuro_neuron_destroy(neuron);
            return 1;
        }

        before = pl_softai_neuro_neuron_forward(sig, xin, 1);
        if (pl_softai_neuro_neuron_learn_delta(sig, xin, 1, 1.0f, 0.5f) != 0) {
            fprintf(stderr, "FAIL learn_delta returned error\n");
            pl_softai_neuro_neuron_destroy(sig);
            pl_softai_neuro_neuron_destroy(neuron);
            return 1;
        }
        after = pl_softai_neuro_neuron_forward(sig, xin, 1);

        if (!(after > before)) {
            fprintf(stderr, "FAIL delta: expected after (%g) > before (%g)\n", after, before);
            ++failures;
        } else {
            printf("OK   delta moves toward 1: %g -> %g\n", before, after);
        }

        pl_softai_neuro_neuron_destroy(sig);
    }

    pl_softai_neuro_neuron_destroy(neuron);

    ok = (failures == 0);
    if (!ok) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }

    printf("All neuron learn tests passed.\n");
    return 0;
}
