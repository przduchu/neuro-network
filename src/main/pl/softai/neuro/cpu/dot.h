#ifndef PL_SOFTAI_NEURO_CPU_DOT_H
#define PL_SOFTAI_NEURO_CPU_DOT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Strategy / Bridge leaf (GoF): dot-product implementations.
 * Concrete Strategies: scalar, neon. Default selected by Factory Method.
 */
typedef float (*pl_softai_neuro_dot_fn)(
    const float *a,
    const float *b,
    size_t n);

typedef struct pl_softai_neuro_dot_strategy {
    const char *id;
    pl_softai_neuro_dot_fn apply;
} pl_softai_neuro_dot_strategy;

float pl_softai_neuro_cpu_dot_scalar(
    const float *a,
    const float *b,
    size_t n);

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
float pl_softai_neuro_cpu_dot_neon(
    const float *a,
    const float *b,
    size_t n);
#endif

/** Default used by neuron forward (NEON on ARM64, else scalar). */
float pl_softai_neuro_cpu_dot(
    const float *a,
    const float *b,
    size_t n);

pl_softai_neuro_dot_strategy pl_softai_neuro_dot_strategy_scalar(void);
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
pl_softai_neuro_dot_strategy pl_softai_neuro_dot_strategy_neon(void);
#endif
/** Factory Method: best concrete Strategy for this host. */
pl_softai_neuro_dot_strategy pl_softai_neuro_dot_strategy_create_auto(void);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_CPU_DOT_H */
