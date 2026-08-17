#ifndef PL_SOFTAI_NEURO_MLP_MLP_TRAIN_H
#define PL_SOFTAI_NEURO_MLP_MLP_TRAIN_H

#include <stddef.h>

#include <pl/softai/neuro/mlp/mlp.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Command (GoF): one supervised MLP train step.
 * Template Method skeleton lives in the execute implementation.
 */
typedef struct pl_softai_neuro_mlp_train_command pl_softai_neuro_mlp_train_command;

struct pl_softai_neuro_mlp_train_command {
    pl_softai_neuro_mlp *mlp;
    const float *inputs;
    size_t input_count;
    const float *targets;
    size_t target_count;
    float learning_rate;
    int (*execute)(pl_softai_neuro_mlp_train_command *self);
};

/**
 * Factory Method: SGD backprop Command (online, single sample).
 * Template Method: forward → deltas → apply SGD updates.
 */
pl_softai_neuro_mlp_train_command pl_softai_neuro_mlp_train_command_sgd(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate);

/**
 * Factory Method: BCE backprop Command (online, single sample). ABI 1.4.
 * Same skeleton as SGD; output delta is (target - y) — valid for a sigmoid
 * output layer where the activation derivative cancels analytically.
 */
pl_softai_neuro_mlp_train_command pl_softai_neuro_mlp_train_command_bce(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_MLP_MLP_TRAIN_H */
