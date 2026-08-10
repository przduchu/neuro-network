#ifndef PL_SOFTAI_NEURO_MLP_MLP_MOMENTUM_H
#define PL_SOFTAI_NEURO_MLP_MLP_MOMENTUM_H

#include <stddef.h>

#include <pl/softai/neuro/mlp/mlp.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Velocity buffer for classical momentum SGD (heavy-ball).
 * Owned separately from the MLP — Factory Method create/destroy.
 * Package: pl.softai.neuro.mlp
 */
typedef struct pl_softai_neuro_momentum_state pl_softai_neuro_momentum_state;

/** Allocate zero velocities matching mlp topology. NULL on mismatch/OOM. */
pl_softai_neuro_momentum_state *pl_softai_neuro_momentum_state_create(
    const pl_softai_neuro_mlp *mlp);

void pl_softai_neuro_momentum_state_destroy(pl_softai_neuro_momentum_state *state);

/**
 * One momentum-SGD step (separate Command path from plain SGD — no flip-flag).
 * v ← μ·v + η·grad; w ← w + v
 * Returns 0 on success.
 */
int pl_softai_neuro_mlp_train_sgd_momentum(
    pl_softai_neuro_mlp *mlp,
    pl_softai_neuro_momentum_state *state,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float momentum);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_MLP_MLP_MOMENTUM_H */
