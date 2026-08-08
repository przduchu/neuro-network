#ifndef PL_SOFTAI_NEURO_SUPPORT_TEST_ASSERT_H
#define PL_SOFTAI_NEURO_SUPPORT_TEST_ASSERT_H

#include <math.h>
#include <stdio.h>

/**
 * Tiny assert helpers for src/test (package pl.softai.neuro.support).
 * Not part of production ABI.
 */
static int pl_softai_neuro_test_failures = 0;

#if defined(__GNUC__) || defined(__clang__)
#define PL_SOFTAI_NEURO_TEST_UNUSED __attribute__((unused))
#else
#define PL_SOFTAI_NEURO_TEST_UNUSED
#endif

static void PL_SOFTAI_NEURO_TEST_UNUSED
pl_softai_neuro_test_expect(const char *name, int condition)
{
    if (!condition) {
        fprintf(stderr, "FAIL %s\n", name);
        ++pl_softai_neuro_test_failures;
    } else {
        printf("OK   %s\n", name);
    }
}

static void PL_SOFTAI_NEURO_TEST_UNUSED
pl_softai_neuro_test_expect_float_eq(const char *name, float got, float expected)
{
    if (got != expected) {
        fprintf(stderr, "FAIL %s: got %g expected %g\n", name, got, expected);
        ++pl_softai_neuro_test_failures;
    } else {
        printf("OK   %s: %g\n", name, got);
    }
}

static void PL_SOFTAI_NEURO_TEST_UNUSED
pl_softai_neuro_test_expect_float_near(
    const char *name,
    float got,
    float expected,
    float eps)
{
    if (fabsf(got - expected) > eps) {
        fprintf(stderr, "FAIL %s: got %g expected %g (eps %g)\n",
                name, got, expected, eps);
        ++pl_softai_neuro_test_failures;
    } else {
        printf("OK   %s: %g\n", name, got);
    }
}

static int PL_SOFTAI_NEURO_TEST_UNUSED
pl_softai_neuro_test_summary(const char *suite_name)
{
    if (pl_softai_neuro_test_failures != 0) {
        fprintf(stderr, "%s: %d failure(s)\n",
                suite_name, pl_softai_neuro_test_failures);
        return 1;
    }
    printf("%s: all passed.\n", suite_name);
    return 0;
}

#endif /* PL_SOFTAI_NEURO_SUPPORT_TEST_ASSERT_H */
