#include <math.h>
#include <stdio.h>

#include <pl/softai/neuro/mlp/mlp.h>
#include <pl/softai/neuro/support/test_assert.h>

int main(void)
{
    size_t sizes[3] = {2, 4, 1};
    pl_softai_neuro_mlp *mlp;
    const float xs[4][2] = {
        {0.f, 0.f}, {0.f, 1.f}, {1.f, 0.f}, {1.f, 1.f}};
    const float ys[4] = {0.f, 1.f, 1.f, 0.f};
    int epoch;
    int s;
    int ok_all = 1;

    mlp = pl_softai_neuro_mlp_create_sigmoid(sizes, 3, 7U);
    pl_softai_neuro_test_expect("create mlp", mlp != NULL);
    if (mlp == NULL) {
        return pl_softai_neuro_test_summary("test_mlp_xor");
    }

    pl_softai_neuro_test_expect(
        "dims",
        pl_softai_neuro_mlp_input_count(mlp) == 2U
            && pl_softai_neuro_mlp_output_count(mlp) == 1U
            && pl_softai_neuro_mlp_layer_count(mlp) == 2U);

    for (epoch = 0; epoch < 5000; ++epoch) {
        for (s = 0; s < 4; ++s) {
            if (pl_softai_neuro_mlp_train_sgd(
                    mlp, xs[s], 2, &ys[s], 1, 0.5f)
                != 0) {
                pl_softai_neuro_test_expect("train step", 0);
                pl_softai_neuro_mlp_destroy(mlp);
                return pl_softai_neuro_test_summary("test_mlp_xor");
            }
        }
    }
    pl_softai_neuro_test_expect("train finished", 1);

    for (s = 0; s < 4; ++s) {
        float y = 0.f;
        float want = ys[s];
        char name[64];
        pl_softai_neuro_mlp_forward(mlp, xs[s], 2, &y, 1);
        snprintf(name, sizeof(name), "xor(%g,%g)~%g", xs[s][0], xs[s][1], want);
        /* thresholded correctness */
        if (!((want > 0.5f && y > 0.5f) || (want < 0.5f && y < 0.5f))) {
            fprintf(stderr, "FAIL %s got %g\n", name, y);
            ok_all = 0;
            ++pl_softai_neuro_test_failures;
        } else {
            printf("OK   %s -> %g\n", name, y);
        }
    }
    pl_softai_neuro_test_expect("xor classified", ok_all);

    pl_softai_neuro_mlp_destroy(mlp);
    return pl_softai_neuro_test_summary("test_mlp_xor");
}
