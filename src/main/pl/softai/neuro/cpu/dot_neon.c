#if defined(__ARM_NEON) || defined(__ARM_NEON__)

#include <arm_neon.h>

#include <pl/softai/neuro/cpu/dot.h>

float pl_softai_neuro_cpu_dot_neon(
    const float *a,
    const float *b,
    size_t n)
{
    size_t i = 0;
    float32x4_t acc = vdupq_n_f32(0.0f);
    float sum;

    if (a == NULL || b == NULL) {
        return 0.0f;
    }

    for (; i + 4U <= n; i += 4U) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        acc = vmlaq_f32(acc, va, vb);
    }

    {
        float tmp[4];
        vst1q_f32(tmp, acc);
        sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    }

    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float pl_softai_neuro_cpu_dot(
    const float *a,
    const float *b,
    size_t n)
{
    return pl_softai_neuro_cpu_dot_neon(a, b, n);
}

pl_softai_neuro_dot_strategy pl_softai_neuro_dot_strategy_neon(void)
{
    pl_softai_neuro_dot_strategy strategy;
    strategy.id = "neon";
    strategy.apply = pl_softai_neuro_cpu_dot_neon;
    return strategy;
}

pl_softai_neuro_dot_strategy pl_softai_neuro_dot_strategy_create_auto(void)
{
    return pl_softai_neuro_dot_strategy_neon();
}

#endif /* NEON */
