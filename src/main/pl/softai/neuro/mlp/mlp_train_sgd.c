#include <pl/softai/neuro/mlp/mlp_train.h>
#include <pl/softai/neuro/mlp/mlp_train_backprop.h>

/**
 * Command (GoF): one online SGD backprop step with squared-error loss.
 * Skeleton lives in mlp_train_backprop (Template Method); this Command
 * supplies the MSE output-delta Strategy: (target - y) * g'(h).
 */
static float mse_output_delta(float target, float y, float gprime)
{
    return (target - y) * gprime;
}

static int sgd_execute(pl_softai_neuro_mlp_train_command *self)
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
        mse_output_delta);
}

pl_softai_neuro_mlp_train_command pl_softai_neuro_mlp_train_command_sgd(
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
    command.execute = sgd_execute;
    return command;
}
