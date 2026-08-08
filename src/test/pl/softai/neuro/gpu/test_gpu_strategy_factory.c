#include <string.h>

#include <pl/softai/neuro/gpu/gpu_strategy.h>
#include <pl/softai/neuro/support/test_assert.h>

int main(void)
{
    const pl_softai_neuro_gpu_strategy *none_strategy;
    const pl_softai_neuro_gpu_strategy *auto_strategy;
    const float w[2] = {1.0f, -1.0f};
    const float b[1] = {0.0f};
    const float x[2] = {0.5f, 0.25f};
    float out = 0.f;
    int rc;

    none_strategy = pl_softai_neuro_gpu_strategy_create_none();
    pl_softai_neuro_test_expect("none strategy != NULL", none_strategy != NULL);
    pl_softai_neuro_test_expect("none unavailable", none_strategy->info.available == 0);
    pl_softai_neuro_test_expect(
        "none backend_id",
        strcmp(none_strategy->info.backend_id, "none") == 0);
    pl_softai_neuro_test_expect(
        "none factory idempotent",
        pl_softai_neuro_gpu_strategy_create_none() == none_strategy);

    rc = none_strategy->dense_forward(none_strategy, 2, 1, w, b, x, &out);
    pl_softai_neuro_test_expect("none forward returns 2", rc == 2);
    pl_softai_neuro_test_expect(
        "none null args -> 1",
        none_strategy->dense_forward(none_strategy, 2, 1, NULL, b, x, &out) == 1);

    auto_strategy = pl_softai_neuro_gpu_strategy_create_auto();
    pl_softai_neuro_test_expect("auto strategy != NULL", auto_strategy != NULL);
    pl_softai_neuro_test_expect(
        "auto factory idempotent",
        pl_softai_neuro_gpu_strategy_create_auto() == auto_strategy);

    if (auto_strategy->info.available) {
        pl_softai_neuro_test_expect(
            "auto prefers cuda when available",
            strcmp(auto_strategy->info.backend_id, "cuda") == 0);
        pl_softai_neuro_test_expect(
            "cuda try_create usable",
            pl_softai_neuro_gpu_strategy_try_create_cuda() == auto_strategy);
    } else {
        pl_softai_neuro_test_expect(
            "auto falls back to none",
            auto_strategy == none_strategy);
        /* Absent CUDA unit returns NULL; linked CUDA with no device also falls back. */
        {
            const pl_softai_neuro_gpu_strategy *cuda_try =
                pl_softai_neuro_gpu_strategy_try_create_cuda();
            pl_softai_neuro_test_expect(
                "cuda unused when auto is none",
                cuda_try == NULL || cuda_try->info.available == 0);
        }
    }

    return pl_softai_neuro_test_summary("test_gpu_strategy_factory");
}
