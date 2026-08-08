#include <pl/softai/neuro/cpu/dot.h>

float pl_softai_neuro_cpu_dot_scalar(
    const float *a,
    const float *b,
    size_t n)
{
    size_t i;
    float sum = 0.0f;

    if (a == NULL || b == NULL) {
        return 0.0f;
    }

    for (i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

pl_softai_neuro_dot_strategy pl_softai_neuro_dot_strategy_scalar(void)
{
    pl_softai_neuro_dot_strategy strategy;
    strategy.id = "scalar";
    strategy.apply = pl_softai_neuro_cpu_dot_scalar;
    return strategy;
}

#if !defined(__ARM_NEON) && !defined(__ARM_NEON__)
float pl_softai_neuro_cpu_dot(
    const float *a,
    const float *b,
    size_t n)
{
    return pl_softai_neuro_cpu_dot_scalar(a, b, n);
}

pl_softai_neuro_dot_strategy pl_softai_neuro_dot_strategy_create_auto(void)
{
    return pl_softai_neuro_dot_strategy_scalar();
}
#endif
