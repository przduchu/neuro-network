#include <math.h>

#include <pl/softai/neuro/gpu/gpu_backend.h>
#include <pl/softai/neuro/neuron/activation.h>
#include <pl/softai/neuro/support/test_assert.h>

int main(void)
{
    const float w[2] = {1.0f, -1.0f};
    const float b[1] = {0.0f};
    const float x[2] = {0.5f, 0.25f};
    float out = 0.f;
    int avail = pl_softai_neuro_gpu_is_available();
    int rc;

    rc = pl_softai_neuro_gpu_dense_forward(2, 1, w, b, x, &out);

    if (!avail) {
        pl_softai_neuro_test_expect("gpu unavailable on this host", avail == 0);
        pl_softai_neuro_test_expect("stub returns unavailable", rc == 2);
    } else {
        float href = b[0] + w[0] * x[0] + w[1] * x[1];
        float yref = pl_softai_neuro_activation_sigmoid(href, NULL);
        pl_softai_neuro_test_expect("gpu forward rc==0", rc == 0);
        pl_softai_neuro_test_expect_float_near("gpu~cpu sigmoid", out, yref, 1e-4f);
    }

    pl_softai_neuro_test_expect(
        "null args -> 1",
        pl_softai_neuro_gpu_dense_forward(2, 1, NULL, b, x, &out) == 1);

    return pl_softai_neuro_test_summary("test_gpu_backend");
}
