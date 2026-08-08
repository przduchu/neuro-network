#ifndef PL_SOFTAI_NEURO_CPU_DOT_H
#define PL_SOFTAI_NEURO_CPU_DOT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Bridge leaf: dot product implementations (scalar / NEON).
 * Selected at link or via explicit *_scalar / *_neon entry points.
 */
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

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_CPU_DOT_H */
