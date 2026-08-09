#include <pl/softai/neuro/engine/engine.h>
#include <pl/softai/neuro/support/test_assert.h>

/**
 * Light tabular topology used by external adapters (sizes only — no domain).
 * Shape: 18 → 16 → 1
 */
int main(void)
{
    const size_t sizes[3] = {18, 16, 1};
    pl_softai_neuro_engine *engine;
    float x[18];
    float y = 0.f;
    float t = 1.f;
    int i;

    pl_softai_neuro_test_expect(
        "abi version set",
        pl_softai_neuro_engine_abi_version() != NULL
            && pl_softai_neuro_engine_abi_version()[0] != '\0');

    for (i = 0; i < 18; ++i) {
        x[i] = 0.05f * (float)(i + 1);
    }

    engine = pl_softai_neuro_engine_create(sizes, 3, 1U);
    pl_softai_neuro_test_expect("create 18-16-1", engine != NULL);
    if (engine == NULL) {
        return pl_softai_neuro_test_summary("test_engine_light_topology");
    }

    pl_softai_neuro_test_expect("in=18", pl_softai_neuro_engine_input_dim(engine) == 18U);
    pl_softai_neuro_test_expect("out=1", pl_softai_neuro_engine_output_dim(engine) == 1U);
    pl_softai_neuro_test_expect(
        "forward",
        pl_softai_neuro_engine_forward(engine, x, 18, &y, 1) == 0);
    pl_softai_neuro_test_expect("y in (0,1)", y > 0.f && y < 1.f);

    for (i = 0; i < 40; ++i) {
        pl_softai_neuro_engine_train_sgd(engine, x, 18, &t, 1, 0.35f);
    }
    {
        float y2 = 0.f;
        pl_softai_neuro_engine_forward(engine, x, 18, &y2, 1);
        pl_softai_neuro_test_expect("learn toward 1", y2 > y);
    }

    pl_softai_neuro_engine_destroy(engine);
    return pl_softai_neuro_test_summary("test_engine_light_topology");
}
