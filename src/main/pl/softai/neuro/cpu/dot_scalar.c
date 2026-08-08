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

#if !defined(__ARM_NEON) && !defined(__ARM_NEON__)
float pl_softai_neuro_cpu_dot(
    const float *a,
    const float *b,
    size_t n)
{
    return pl_softai_neuro_cpu_dot_scalar(a, b, n);
}
#endif
