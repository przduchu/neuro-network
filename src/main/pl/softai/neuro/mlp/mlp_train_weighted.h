#ifndef PL_SOFTAI_NEURO_MLP_MLP_TRAIN_WEIGHTED_H
#define PL_SOFTAI_NEURO_MLP_MLP_TRAIN_WEIGHTED_H

#include <stddef.h>

#include <pl/softai/neuro/mlp/mlp_train.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Command (GoF): one weighted supervised MLP train step.
 *
 * Separate Command type from plain SGD (no flip-flag on the SGD Command):
 * the per-example weight is an explicit contract for consumers that pool
 * examples with non-uniform importance (similarity / recency weighting).
 * weight semantics: 1.0 == plain SGD, 0.0 == no-op success, < 0 == error.
 */
typedef struct pl_softai_neuro_mlp_train_weighted_command
    pl_softai_neuro_mlp_train_weighted_command;

struct pl_softai_neuro_mlp_train_weighted_command {
    pl_softai_neuro_mlp_train_command inner;
    float weight;
    int (*execute)(pl_softai_neuro_mlp_train_weighted_command *self);
};

/**
 * Factory Method: weighted SGD backprop Command (online, single sample).
 * Decorator over the SGD Command: the SGD update is linear in learning_rate,
 * so the exact weighted gradient step is the inner Command at rate lr*weight.
 */
pl_softai_neuro_mlp_train_weighted_command
pl_softai_neuro_mlp_train_command_sgd_weighted(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight);

/**
 * Factory Method: weighted BCE Command (Decorator over the BCE Command,
 * same linear-in-learning-rate weighting contract). ABI 1.4.
 */
pl_softai_neuro_mlp_train_weighted_command
pl_softai_neuro_mlp_train_command_bce_weighted(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_MLP_MLP_TRAIN_WEIGHTED_H */
