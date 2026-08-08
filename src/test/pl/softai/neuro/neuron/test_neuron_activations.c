#include <math.h>

#include <pl/softai/neuro/neuron/activation.h>
#include <pl/softai/neuro/neuron/neuron.h>
#include <pl/softai/neuro/support/test_assert.h>

int main(void)
{
    const float w[1] = {1.0f};
    const float x_pos[1] = {2.0f};
    const float x_neg[1] = {-2.0f};
    pl_softai_neuro_neuron *relu;
    pl_softai_neuro_neuron *th;
    pl_softai_neuro_activation sig = pl_softai_neuro_activation_strategy_sigmoid();
    pl_softai_neuro_activation tanh_s = pl_softai_neuro_activation_strategy_tanh();
    pl_softai_neuro_activation relu_s = pl_softai_neuro_activation_strategy_relu();

    pl_softai_neuro_test_expect("sigmoid deriv != NULL", sig.derivative != NULL);
    pl_softai_neuro_test_expect("tanh deriv != NULL", tanh_s.derivative != NULL);
    pl_softai_neuro_test_expect("relu deriv != NULL", relu_s.derivative != NULL);
    pl_softai_neuro_test_expect_float_near(
        "sigmoid deriv at 0.5",
        sig.derivative(0.5f, 0.0f, NULL),
        0.25f,
        1e-6f);

    relu = pl_softai_neuro_neuron_create_relu(1, w, 0.0f);
    th = pl_softai_neuro_neuron_create_tanh(1, w, 0.0f);
    pl_softai_neuro_test_expect("relu neuron", relu != NULL);
    pl_softai_neuro_test_expect("tanh neuron", th != NULL);
    if (relu && th) {
        pl_softai_neuro_test_expect_float_eq(
            "relu(+)", pl_softai_neuro_neuron_forward(relu, x_pos, 1), 2.0f);
        pl_softai_neuro_test_expect_float_eq(
            "relu(-)", pl_softai_neuro_neuron_forward(relu, x_neg, 1), 0.0f);
        pl_softai_neuro_test_expect_float_near(
            "tanh(+)",
            pl_softai_neuro_neuron_forward(th, x_pos, 1),
            tanhf(2.0f),
            1e-5f);
    }

    pl_softai_neuro_neuron_destroy(relu);
    pl_softai_neuro_neuron_destroy(th);
    return pl_softai_neuro_test_summary("test_neuron_activations");
}
