#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <pl/softai/neuro/engine/engine.h>
#include <pl/softai/neuro/support/test_assert.h>

/**
 * Deeper tabular topology used by external adapters (sizes only — no domain).
 * Shape: 18 → 32 → 16 → 1 (challenger-B class in adapters).
 */
int main(void)
{
    const size_t sizes[4] = {18, 32, 16, 1};
    pl_softai_neuro_engine *engine;
    float x[18];
    float y = 0.f;
    float t = 1.f;
    int i;
    const char *tmp = "test_deep_topology_weights.bin";

    pl_softai_neuro_test_expect(
        "abi 1.3+ (semver minor >= 3)",
        pl_softai_neuro_engine_abi_version() != NULL
            && strncmp(pl_softai_neuro_engine_abi_version(), "1.", 2) == 0
            && atoi(pl_softai_neuro_engine_abi_version() + 2) >= 3);

    for (i = 0; i < 18; ++i) {
        x[i] = 0.04f * (float)(i + 1);
    }

    engine = pl_softai_neuro_engine_create(sizes, 4, 2U);
    pl_softai_neuro_test_expect("create 18-32-16-1", engine != NULL);
    if (engine == NULL) {
        return pl_softai_neuro_test_summary("test_engine_deep_topology");
    }

    pl_softai_neuro_test_expect("in=18", pl_softai_neuro_engine_input_dim(engine) == 18U);
    pl_softai_neuro_test_expect("out=1", pl_softai_neuro_engine_output_dim(engine) == 1U);
    pl_softai_neuro_test_expect(
        "forward",
        pl_softai_neuro_engine_forward(engine, x, 18, &y, 1) == 0);
    pl_softai_neuro_test_expect("y in (0,1)", y > 0.f && y < 1.f);

    for (i = 0; i < 60; ++i) {
        pl_softai_neuro_engine_train_sgd(engine, x, 18, &t, 1, 0.25f);
    }
    {
        float y2 = 0.f;
        pl_softai_neuro_engine_forward(engine, x, 18, &y2, 1);
        pl_softai_neuro_test_expect("learn toward 1", y2 > y);
    }

    pl_softai_neuro_test_expect("save", pl_softai_neuro_engine_save(engine, tmp) == 0);
    {
        pl_softai_neuro_engine *loaded = pl_softai_neuro_engine_load(tmp);
        float y3 = 0.f;
        float y4 = 0.f;
        pl_softai_neuro_test_expect("load", loaded != NULL);
        if (loaded != NULL) {
            pl_softai_neuro_engine_forward(engine, x, 18, &y3, 1);
            pl_softai_neuro_engine_forward(loaded, x, 18, &y4, 1);
            pl_softai_neuro_test_expect("roundtrip close", (y3 - y4) * (y3 - y4) < 1e-10f);
            pl_softai_neuro_engine_destroy(loaded);
        }
    }
    remove(tmp);

    pl_softai_neuro_engine_destroy(engine);
    return pl_softai_neuro_test_summary("test_engine_deep_topology");
}
