#include <pl/softai/neuro/engine/engine.h>
#include <pl/softai/neuro/support/test_assert.h>

/**
 * Embedding accessor (ABI 1.3): hidden_dim reports the last hidden layer
 * width, forward_embed exposes its activations deterministically, and a net
 * without a hidden layer refuses (no representation to expose).
 */
int main(void)
{
    const size_t sizes[4] = {18, 32, 16, 1};
    const size_t flat_sizes[2] = {18, 1};
    pl_softai_neuro_engine *engine;
    pl_softai_neuro_engine *flat;
    float x[18];
    float emb_a[16];
    float emb_b[16];
    float small[4];
    float t = 1.f;
    int i;
    int same;
    int changed;

    for (i = 0; i < 18; ++i) {
        x[i] = 0.04f * (float)(i + 1);
    }

    engine = pl_softai_neuro_engine_create(sizes, 4, 5U);
    pl_softai_neuro_test_expect("create", engine != NULL);
    pl_softai_neuro_test_expect(
        "hidden dim", pl_softai_neuro_engine_hidden_dim(engine) == 16U);

    pl_softai_neuro_test_expect(
        "embed ok",
        pl_softai_neuro_engine_forward_embed(engine, x, 18, emb_a, 16) == 0);
    pl_softai_neuro_test_expect(
        "embed deterministic",
        pl_softai_neuro_engine_forward_embed(engine, x, 18, emb_b, 16) == 0);
    same = 1;
    for (i = 0; i < 16; ++i) {
        if ((emb_a[i] - emb_b[i]) * (emb_a[i] - emb_b[i]) > 1e-12f) {
            same = 0;
        }
        /* sigmoid activations live in (0, 1) */
        if (emb_a[i] <= 0.0f || emb_a[i] >= 1.0f) {
            same = -1;
        }
    }
    pl_softai_neuro_test_expect("same input same embedding", same == 1);

    /* capacity too small is an error */
    pl_softai_neuro_test_expect(
        "small capacity rejected",
        pl_softai_neuro_engine_forward_embed(engine, x, 18, small, 4) != 0);

    /* training moves the representation */
    for (i = 0; i < 50; ++i) {
        pl_softai_neuro_engine_train_sgd(engine, x, 18, &t, 1, 0.3f);
    }
    pl_softai_neuro_test_expect(
        "embed after train ok",
        pl_softai_neuro_engine_forward_embed(engine, x, 18, emb_b, 16) == 0);
    changed = 0;
    for (i = 0; i < 16; ++i) {
        if ((emb_a[i] - emb_b[i]) * (emb_a[i] - emb_b[i]) > 1e-10f) {
            changed = 1;
        }
    }
    pl_softai_neuro_test_expect("training moves embedding", changed == 1);

    /* [input, output] net: no hidden layer to expose */
    flat = pl_softai_neuro_engine_create(flat_sizes, 2, 3U);
    pl_softai_neuro_test_expect("create flat", flat != NULL);
    pl_softai_neuro_test_expect(
        "flat hidden dim 0", pl_softai_neuro_engine_hidden_dim(flat) == 0U);
    pl_softai_neuro_test_expect(
        "flat embed rejected",
        pl_softai_neuro_engine_forward_embed(flat, x, 18, emb_a, 16) != 0);

    pl_softai_neuro_engine_destroy(engine);
    pl_softai_neuro_engine_destroy(flat);
    return pl_softai_neuro_test_summary("test_engine_embed");
}
