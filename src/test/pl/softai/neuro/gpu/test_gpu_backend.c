#include <math.h>
#include <string.h>

#include <pl/softai/neuro/gpu/gpu_backend.h>
#include <pl/softai/neuro/neuron/activation.h>
#include <pl/softai/neuro/support/test_assert.h>

int main(void)
{
    const float w[2] = {1.0f, -1.0f};
    const float b[1] = {0.0f};
    const float x[2] = {0.5f, 0.25f};
    float out = 0.f;
    pl_softai_neuro_gpu_device_info info;
    const pl_softai_neuro_gpu_backend *backend;
    int rc;

    pl_softai_neuro_gpu_probe(&info);
    backend = pl_softai_neuro_gpu_backend_auto();

    pl_softai_neuro_test_expect("backend != NULL", backend != NULL);
    pl_softai_neuro_test_expect("probe backend_id set", info.backend_id[0] != '\0');
    pl_softai_neuro_test_expect(
        "auto info matches probe",
        strcmp(backend->info.backend_id, info.backend_id) == 0);
    pl_softai_neuro_test_expect(
        "is_available matches probe",
        pl_softai_neuro_gpu_is_available() == info.available);

    printf("detected backend=%s name=%s sm=%d available=%d\n",
           info.backend_id,
           info.name,
           info.sm,
           info.available);

    rc = pl_softai_neuro_gpu_dense_forward(2, 1, w, b, x, &out);

    if (!info.available) {
        pl_softai_neuro_test_expect("backend_id is none", strcmp(info.backend_id, "none") == 0);
        pl_softai_neuro_test_expect("device_index < 0", info.device_index < 0);
        pl_softai_neuro_test_expect("forward unavailable", rc == 2);
    } else {
        float href = b[0] + w[0] * x[0] + w[1] * x[1];
        float yref = pl_softai_neuro_activation_sigmoid(href, NULL);
        pl_softai_neuro_test_expect("backend_id is cuda", strcmp(info.backend_id, "cuda") == 0);
        pl_softai_neuro_test_expect("sm > 0", info.sm > 0);
        pl_softai_neuro_test_expect("threads > 0", info.recommended_threads > 0);
        pl_softai_neuro_test_expect("gpu forward rc==0", rc == 0);
        pl_softai_neuro_test_expect_float_near("gpu~cpu sigmoid", out, yref, 1e-4f);
    }

    pl_softai_neuro_test_expect(
        "null args -> 1",
        pl_softai_neuro_gpu_dense_forward(2, 1, NULL, b, x, &out) == 1);

    return pl_softai_neuro_test_summary("test_gpu_backend");
}
