#include <pl/softai/neuro/engine/engine.h>
#include <pl/softai/neuro/support/test_assert.h>

/**
 * Weighted SGD Command semantics:
 *   weight=1.0 tracks plain SGD exactly (same seed, same steps),
 *   weight=0.0 is a no-op success,
 *   weight=0.5 equals plain SGD at half the learning rate,
 *   weight<0 is an error.
 */
int main(void)
{
    const size_t sizes[3] = {18, 16, 1};
    pl_softai_neuro_engine *plain;
    pl_softai_neuro_engine *weighted;
    pl_softai_neuro_engine *half_lr;
    pl_softai_neuro_engine *half_w;
    float x[18];
    float t = 1.f;
    float y_a = 0.f;
    float y_b = 0.f;
    float before = 0.f;
    float after = 0.f;
    int i;

    for (i = 0; i < 18; ++i) {
        x[i] = 0.05f * (float)(i + 1);
    }

    /* weight=1.0 == plain SGD */
    plain = pl_softai_neuro_engine_create(sizes, 3, 7U);
    weighted = pl_softai_neuro_engine_create(sizes, 3, 7U);
    pl_softai_neuro_test_expect("create", plain != NULL && weighted != NULL);
    for (i = 0; i < 20; ++i) {
        pl_softai_neuro_engine_train_sgd(plain, x, 18, &t, 1, 0.2f);
        pl_softai_neuro_test_expect(
            "w=1 step ok",
            pl_softai_neuro_engine_train_sgd_weighted(
                weighted, x, 18, &t, 1, 0.2f, 1.0f)
                == 0);
    }
    pl_softai_neuro_engine_forward(plain, x, 18, &y_a, 1);
    pl_softai_neuro_engine_forward(weighted, x, 18, &y_b, 1);
    pl_softai_neuro_test_expect(
        "w=1 tracks plain", (y_a - y_b) * (y_a - y_b) < 1e-12f);

    /* weight=0.0 == no-op success */
    pl_softai_neuro_engine_forward(weighted, x, 18, &before, 1);
    pl_softai_neuro_test_expect(
        "w=0 rc ok",
        pl_softai_neuro_engine_train_sgd_weighted(
            weighted, x, 18, &t, 1, 0.2f, 0.0f)
            == 0);
    pl_softai_neuro_engine_forward(weighted, x, 18, &after, 1);
    pl_softai_neuro_test_expect(
        "w=0 no-op", (before - after) * (before - after) < 1e-12f);

    /* weight=0.5 == plain SGD at lr/2 */
    half_lr = pl_softai_neuro_engine_create(sizes, 3, 11U);
    half_w = pl_softai_neuro_engine_create(sizes, 3, 11U);
    pl_softai_neuro_test_expect("create half", half_lr != NULL && half_w != NULL);
    for (i = 0; i < 20; ++i) {
        pl_softai_neuro_engine_train_sgd(half_lr, x, 18, &t, 1, 0.1f);
        pl_softai_neuro_engine_train_sgd_weighted(
            half_w, x, 18, &t, 1, 0.2f, 0.5f);
    }
    pl_softai_neuro_engine_forward(half_lr, x, 18, &y_a, 1);
    pl_softai_neuro_engine_forward(half_w, x, 18, &y_b, 1);
    pl_softai_neuro_test_expect(
        "w=0.5 == lr/2", (y_a - y_b) * (y_a - y_b) < 1e-12f);

    /* weight<0 == error */
    pl_softai_neuro_test_expect(
        "w<0 rejected",
        pl_softai_neuro_engine_train_sgd_weighted(
            weighted, x, 18, &t, 1, 0.2f, -1.0f)
            != 0);

    pl_softai_neuro_engine_destroy(plain);
    pl_softai_neuro_engine_destroy(weighted);
    pl_softai_neuro_engine_destroy(half_lr);
    pl_softai_neuro_engine_destroy(half_w);
    return pl_softai_neuro_test_summary("test_engine_weighted");
}
