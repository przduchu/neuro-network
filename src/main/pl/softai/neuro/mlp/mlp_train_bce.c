#include <pl/softai/neuro/mlp/mlp_train.h>
#include <pl/softai/neuro/mlp/mlp_train_backprop.h>
#include <pl/softai/neuro/mlp/mlp_train_weighted.h>

/**
 * Command (GoF): one online backprop step with binary cross-entropy loss.
 *
 * Contract: the OUTPUT layer must be sigmoid (targets in [0,1]). For
 * sigmoid + BCE the output delta simplifies analytically to (target - y):
 * dL/dh = y - t, so the g'(h) factor cancels — faster, saturation-free
 * gradient and better-calibrated probabilities than MSE.
 * Hidden layers keep their own activation derivative via the shared
 * Template Method skeleton (mlp_train_backprop).
 */
static float bce_output_delta(float target, float y, float gprime)
{
    (void)gprime; /* cancels for sigmoid output + BCE */
    return target - y;
}

static int bce_execute(pl_softai_neuro_mlp_train_command *self)
{
    if (self == NULL) {
        return 1;
    }
    return pl_softai_neuro_mlp_train_backprop_step(
        self->mlp,
        self->inputs,
        self->input_count,
        self->targets,
        self->target_count,
        self->learning_rate,
        bce_output_delta);
}

pl_softai_neuro_mlp_train_command pl_softai_neuro_mlp_train_command_bce(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate)
{
    pl_softai_neuro_mlp_train_command command;
    command.mlp = mlp;
    command.inputs = inputs;
    command.input_count = input_count;
    command.targets = targets;
    command.target_count = target_count;
    command.learning_rate = learning_rate;
    command.execute = bce_execute;
    return command;
}

int pl_softai_neuro_mlp_train_bce(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate)
{
    pl_softai_neuro_mlp_train_command command =
        pl_softai_neuro_mlp_train_command_bce(
            mlp, inputs, input_count, targets, target_count, learning_rate);
    if (command.execute == NULL) {
        return 1;
    }
    return command.execute(&command);
}

/**
 * Decorator (GoF) over the BCE Command: identical weighting contract as
 * weighted SGD — the update is linear in learning_rate, so the exact
 * weighted step is the inner Command at rate lr*weight.
 * weight semantics: 1.0 == plain BCE, 0.0 == no-op success, < 0 == error.
 */
static int bce_weighted_execute(pl_softai_neuro_mlp_train_weighted_command *self)
{
    if (self == NULL || self->weight < 0.0f) {
        return 1;
    }
    if (self->weight == 0.0f) {
        return 0; /* zero-weight example: exact no-op by definition */
    }
    self->inner.learning_rate = self->inner.learning_rate * self->weight;
    return self->inner.execute(&self->inner);
}

pl_softai_neuro_mlp_train_weighted_command
pl_softai_neuro_mlp_train_command_bce_weighted(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight)
{
    pl_softai_neuro_mlp_train_weighted_command command;
    command.inner = pl_softai_neuro_mlp_train_command_bce(
        mlp, inputs, input_count, targets, target_count, learning_rate);
    command.weight = weight;
    command.execute = bce_weighted_execute;
    return command;
}

int pl_softai_neuro_mlp_train_bce_weighted(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight)
{
    pl_softai_neuro_mlp_train_weighted_command command =
        pl_softai_neuro_mlp_train_command_bce_weighted(
            mlp, inputs, input_count, targets, target_count,
            learning_rate, weight);
    return command.execute(&command);
}
