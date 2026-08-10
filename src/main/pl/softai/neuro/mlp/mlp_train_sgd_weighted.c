#include <pl/softai/neuro/mlp/mlp_train_weighted.h>

/**
 * Decorator (GoF) over the SGD Command: scale this example's gradient by
 * weight. The SGD update rule is linear in learning_rate (dw = lr * d * a,
 * db = lr * d), so executing the inner Command at lr*weight IS the exact
 * weighted step — one canonical backprop, no duplicated math.
 */
static int weighted_execute(pl_softai_neuro_mlp_train_weighted_command *self)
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
pl_softai_neuro_mlp_train_command_sgd_weighted(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight)
{
    pl_softai_neuro_mlp_train_weighted_command command;
    command.inner = pl_softai_neuro_mlp_train_command_sgd(
        mlp, inputs, input_count, targets, target_count, learning_rate);
    command.weight = weight;
    command.execute = weighted_execute;
    return command;
}

int pl_softai_neuro_mlp_train_sgd_weighted(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight)
{
    pl_softai_neuro_mlp_train_weighted_command command =
        pl_softai_neuro_mlp_train_command_sgd_weighted(
            mlp, inputs, input_count, targets, target_count,
            learning_rate, weight);
    return command.execute(&command);
}
