#include <stdio.h>
#include <string.h>

#include <pl/softai/neuro/engine/engine.h>
#include <pl/softai/neuro/support/test_assert.h>

int main(void)
{
    /* Abstract tabular topology: N→H→1 (no domain meaning in this package). */
    const size_t sizes[3] = {8, 16, 1};
    pl_softai_neuro_engine *engine;
    pl_softai_neuro_engine *loaded;
    float x[8];
    float y = 0.f;
    float t = 1.f;
    const char *path = "test_engine.weights";
    int i;

    for (i = 0; i < 8; ++i) {
        x[i] = 0.1f * (float)(i + 1);
    }

    pl_softai_neuro_test_expect(
        "abi version",
        pl_softai_neuro_engine_abi_version() != NULL);
    pl_softai_neuro_test_expect(
        "abi 1.5.0",
        strcmp(pl_softai_neuro_engine_abi_version(), "1.5.0") == 0);

    engine = pl_softai_neuro_engine_create(sizes, 3, 11U);
    pl_softai_neuro_test_expect("create", engine != NULL);
    if (engine == NULL) {
        return pl_softai_neuro_test_summary("test_engine_abi");
    }

    pl_softai_neuro_test_expect("input_dim", pl_softai_neuro_engine_input_dim(engine) == 8U);
    pl_softai_neuro_test_expect("output_dim", pl_softai_neuro_engine_output_dim(engine) == 1U);
    pl_softai_neuro_test_expect(
        "forward",
        pl_softai_neuro_engine_forward(engine, x, 8, &y, 1) == 0);
    pl_softai_neuro_test_expect("y in (0,1)", y > 0.f && y < 1.f);

    for (i = 0; i < 40; ++i) {
        pl_softai_neuro_test_expect(
            "train",
            pl_softai_neuro_engine_train_sgd(engine, x, 8, &t, 1, 0.4f) == 0);
    }
    {
        float batch_x[16];
        float batch_t[2];
        float y2 = 0.f;
        int j;
        for (j = 0; j < 8; ++j) {
            batch_x[j] = x[j];
            batch_x[8 + j] = x[j] * 0.9f;
        }
        batch_t[0] = 1.f;
        batch_t[1] = 1.f;
        pl_softai_neuro_test_expect(
            "train_batch",
            pl_softai_neuro_engine_train_sgd_batch(
                engine, batch_x, 2, 8, batch_t, 1, 0.4f) == 0);
        pl_softai_neuro_engine_forward(engine, x, 8, &y2, 1);
        pl_softai_neuro_test_expect("trained toward 1", y2 > y);
    }

    pl_softai_neuro_test_expect("save", pl_softai_neuro_engine_save(engine, path) == 0);
    loaded = pl_softai_neuro_engine_load(path);
    pl_softai_neuro_test_expect("load", loaded != NULL);
    if (loaded != NULL) {
        float ya = 0.f;
        float yb = 0.f;
        pl_softai_neuro_engine_forward(engine, x, 8, &ya, 1);
        pl_softai_neuro_engine_forward(loaded, x, 8, &yb, 1);
        pl_softai_neuro_test_expect_float_near("roundtrip", ya, yb, 1e-5f);
        pl_softai_neuro_engine_destroy(loaded);
    }

    remove(path);
    pl_softai_neuro_engine_destroy(engine);
    return pl_softai_neuro_test_summary("test_engine_abi");
}
