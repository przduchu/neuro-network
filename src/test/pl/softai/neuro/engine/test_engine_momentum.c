#include <pl/softai/neuro/engine/engine.h>
#include <pl/softai/neuro/support/test_assert.h>

/**
 * Momentum SGD Command vs plain SGD on the same deep topology seed.
 * Separate API path (no flip-flag): train_sgd_momentum + momentum_state.
 */
int main(void)
{
    const size_t sizes[4] = {18, 32, 16, 1};
    pl_softai_neuro_engine *plain;
    pl_softai_neuro_engine *mom;
    pl_softai_neuro_momentum_state *state;
    float x[18];
    float t = 1.f;
    float y_plain0 = 0.f;
    float y_mom0 = 0.f;
    float y_plain = 0.f;
    float y_mom = 0.f;
    int i;

    for (i = 0; i < 18; ++i) {
        x[i] = 0.03f * (float)(i + 1);
    }

    plain = pl_softai_neuro_engine_create(sizes, 4, 9U);
    mom = pl_softai_neuro_engine_create(sizes, 4, 9U);
    pl_softai_neuro_test_expect("create plain", plain != NULL);
    pl_softai_neuro_test_expect("create mom", mom != NULL);
    if (plain == NULL || mom == NULL) {
        pl_softai_neuro_engine_destroy(plain);
        pl_softai_neuro_engine_destroy(mom);
        return pl_softai_neuro_test_summary("test_engine_momentum");
    }

    state = pl_softai_neuro_engine_momentum_state_create(mom);
    pl_softai_neuro_test_expect("momentum state", state != NULL);
    if (state == NULL) {
        pl_softai_neuro_engine_destroy(plain);
        pl_softai_neuro_engine_destroy(mom);
        return pl_softai_neuro_test_summary("test_engine_momentum");
    }

    pl_softai_neuro_engine_forward(plain, x, 18, &y_plain0, 1);
    pl_softai_neuro_engine_forward(mom, x, 18, &y_mom0, 1);
    pl_softai_neuro_test_expect("same init", (y_plain0 - y_mom0) * (y_plain0 - y_mom0) < 1e-12f);

    for (i = 0; i < 25; ++i) {
        pl_softai_neuro_engine_train_sgd(plain, x, 18, &t, 1, 0.2f);
        pl_softai_neuro_test_expect(
            "mom step",
            pl_softai_neuro_engine_train_sgd_momentum(
                mom, state, x, 18, &t, 1, 0.2f, 0.9f)
                == 0);
    }

    pl_softai_neuro_engine_forward(plain, x, 18, &y_plain, 1);
    pl_softai_neuro_engine_forward(mom, x, 18, &y_mom, 1);
    pl_softai_neuro_test_expect("plain learned", y_plain > y_plain0);
    pl_softai_neuro_test_expect("mom learned", y_mom > y_mom0);
    /* Momentum should move at least as far toward the target on this toy step. */
    pl_softai_neuro_test_expect("mom not worse", y_mom + 1e-5f >= y_plain);

    pl_softai_neuro_engine_momentum_state_destroy(state);
    pl_softai_neuro_engine_destroy(plain);
    pl_softai_neuro_engine_destroy(mom);
    return pl_softai_neuro_test_summary("test_engine_momentum");
}
