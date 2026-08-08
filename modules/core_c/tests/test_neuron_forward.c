#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <pl/softai/neuro/neuron/neuron.h>

static int failures = 0;

static void expect_float(const char *name, float got, float expected, float eps)
{
    if (fabsf(got - expected) > eps) {
        fprintf(stderr, "FAIL %s: got %g expected %g\n", name, got, expected);
        ++failures;
    } else {
        printf("OK   %s: %g\n", name, got);
    }
}

int main(void)
{
    /* AND-like step neuron: fire when both inputs are 1 (w=1,1 bias=-1.5) */
    const float weights[2] = {1.0f, 1.0f};
    const float bias = -1.5f;
    pl_softai_neuro_neuron *step;
    pl_softai_neuro_neuron *sigmoid;
    const float in00[2] = {0.0f, 0.0f};
    const float in01[2] = {0.0f, 1.0f};
    const float in11[2] = {1.0f, 1.0f};
    const float sig_in[1] = {0.0f};
    const float sig_w[1] = {1.0f};

    step = pl_softai_neuro_neuron_create_step(2, weights, bias);
    if (step == NULL) {
        fprintf(stderr, "FAIL create_step returned NULL\n");
        return 1;
    }

    expect_float("step(0,0)", pl_softai_neuro_neuron_forward(step, in00, 2), 0.0f, 0.0f);
    expect_float("step(0,1)", pl_softai_neuro_neuron_forward(step, in01, 2), 0.0f, 0.0f);
    expect_float("step(1,1)", pl_softai_neuro_neuron_forward(step, in11, 2), 1.0f, 0.0f);

    pl_softai_neuro_neuron_destroy(step);

    /* sigmoid(0) with w=1, b=0 -> 0.5 */
    sigmoid = pl_softai_neuro_neuron_create_sigmoid(1, sig_w, 0.0f);
    if (sigmoid == NULL) {
        fprintf(stderr, "FAIL create_sigmoid returned NULL\n");
        return 1;
    }

    expect_float(
        "sigmoid(0)",
        pl_softai_neuro_neuron_forward(sigmoid, sig_in, 1),
        0.5f,
        1e-6f);

    pl_softai_neuro_neuron_destroy(sigmoid);

    if (failures != 0) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }

    printf("All neuron forward tests passed.\n");
    return 0;
}
