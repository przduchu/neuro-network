#include <stdio.h>
#include <time.h>

#include <pl/softai/neuro/cpu/dot.h>
#include <pl/softai/neuro/support/test_assert.h>

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void)
{
    enum { N = 1024, REPS = 20000 };
    float a[N];
    float b[N];
    size_t i;
    float s;
    float d;
    double t0;
    double t1;
    double t_scalar;
    double t_fast;

    for (i = 0; i < (size_t)N; ++i) {
        a[i] = (float)i * 0.001f;
        b[i] = (float)(N - i) * 0.001f;
    }

    s = pl_softai_neuro_cpu_dot_scalar(a, b, N);
    d = pl_softai_neuro_cpu_dot(a, b, N);
    pl_softai_neuro_test_expect_float_near("dot default~scalar", d, s, 1e-3f);

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    {
        float n = pl_softai_neuro_cpu_dot_neon(a, b, N);
        pl_softai_neuro_test_expect_float_near("neon~scalar", n, s, 1e-3f);
    }
#endif

    t0 = now_sec();
    for (i = 0; i < (size_t)REPS; ++i) {
        s += pl_softai_neuro_cpu_dot_scalar(a, b, N);
    }
    t1 = now_sec();
    t_scalar = t1 - t0;

    t0 = now_sec();
    for (i = 0; i < (size_t)REPS; ++i) {
        d += pl_softai_neuro_cpu_dot(a, b, N);
    }
    t1 = now_sec();
    t_fast = t1 - t0;

    printf("profile scalar=%.6fs default=%.6fs (checksum s=%g d=%g)\n",
           t_scalar,
           t_fast,
           s,
           d);
    pl_softai_neuro_test_expect("profile ran", t_scalar > 0.0 && t_fast > 0.0);

    return pl_softai_neuro_test_summary("test_dot_neon");
}
