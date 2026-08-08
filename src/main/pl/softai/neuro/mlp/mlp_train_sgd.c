#include <stdlib.h>

#include <pl/softai/neuro/mlp/mlp_internal.h>
#include <pl/softai/neuro/mlp/mlp_train.h>
#include <pl/softai/neuro/neuron/neuron.h>

/**
 * Template Method (GoF) skeleton for one online SGD backprop step:
 *   forward → output deltas → hidden deltas → apply SGD updates.
 */
static int sgd_execute(pl_softai_neuro_mlp_train_command *self)
{
    pl_softai_neuro_mlp *mlp;
    float **activations;
    size_t *activation_sizes;
    size_t layer_count;
    size_t li;
    size_t j;
    size_t k;
    float **deltas;

    if (self == NULL || self->mlp == NULL || self->inputs == NULL
        || self->targets == NULL || self->learning_rate <= 0.0f) {
        return 1;
    }

    mlp = self->mlp;
    layer_count = pl_softai_neuro_mlp_layer_count(mlp);
    activations = pl_softai_neuro_mlp_activations(mlp);
    activation_sizes = pl_softai_neuro_mlp_activation_sizes(mlp);
    if (activations == NULL || activation_sizes == NULL || layer_count == 0U) {
        return 1;
    }
    if (self->target_count != pl_softai_neuro_mlp_output_count(mlp)) {
        return 1;
    }
    if (pl_softai_neuro_mlp_forward(
            mlp, self->inputs, self->input_count, NULL, 0)
        != 0) {
        return 1;
    }

    deltas = (float **)calloc(layer_count, sizeof(float *));
    if (deltas == NULL) {
        return 1;
    }
    for (li = 0; li < layer_count; ++li) {
        size_t n = activation_sizes[li + 1U];
        deltas[li] = (float *)calloc(n, sizeof(float));
        if (deltas[li] == NULL) {
            for (k = 0; k < li; ++k) {
                free(deltas[k]);
            }
            free(deltas);
            return 1;
        }
    }

    /* Output layer deltas */
    {
        size_t out_i = layer_count - 1U;
        size_t n_out = activation_sizes[layer_count];
        pl_softai_neuro_layer *layer = pl_softai_neuro_mlp_layer_at(mlp, out_i);

        for (j = 0; j < n_out; ++j) {
            const pl_softai_neuro_neuron *neuron =
                pl_softai_neuro_layer_neuron_at_const(layer, j);
            pl_softai_neuro_activation act =
                pl_softai_neuro_neuron_activation(neuron);
            float y = activations[layer_count][j];
            float h;
            float err = self->targets[j] - y;
            float gprime;

            if (neuron == NULL || act.derivative == NULL
                || pl_softai_neuro_neuron_net(
                       neuron,
                       activations[out_i],
                       activation_sizes[out_i],
                       &h)
                    != 0) {
                goto fail;
            }
            gprime = act.derivative(y, h, act.ctx);
            deltas[out_i][j] = err * gprime;
        }
    }

    /* Hidden layers */
    for (li = layer_count - 1U; li > 0U; --li) {
        size_t n_here = activation_sizes[li];
        size_t n_next = activation_sizes[li + 1U];
        pl_softai_neuro_layer *layer = pl_softai_neuro_mlp_layer_at(mlp, li - 1U);
        pl_softai_neuro_layer *next = pl_softai_neuro_mlp_layer_at(mlp, li);

        for (j = 0; j < n_here; ++j) {
            const pl_softai_neuro_neuron *neuron =
                pl_softai_neuro_layer_neuron_at_const(layer, j);
            pl_softai_neuro_activation act =
                pl_softai_neuro_neuron_activation(neuron);
            float y = activations[li][j];
            float h;
            float sum = 0.0f;
            float gprime;

            if (neuron == NULL || act.derivative == NULL
                || pl_softai_neuro_neuron_net(
                       neuron,
                       activations[li - 1U],
                       activation_sizes[li - 1U],
                       &h)
                    != 0) {
                goto fail;
            }

            for (k = 0; k < n_next; ++k) {
                const pl_softai_neuro_neuron *nnext =
                    pl_softai_neuro_layer_neuron_at_const(next, k);
                const float *w = pl_softai_neuro_neuron_weights(nnext);
                if (w == NULL) {
                    goto fail;
                }
                sum += w[j] * deltas[li][k];
            }
            gprime = act.derivative(y, h, act.ctx);
            deltas[li - 1U][j] = sum * gprime;
        }
    }

    /* SGD weight updates (optimizer Strategy leaf) */
    for (li = 0; li < layer_count; ++li) {
        size_t n_out = activation_sizes[li + 1U];
        size_t n_in = activation_sizes[li];
        pl_softai_neuro_layer *layer = pl_softai_neuro_mlp_layer_at(mlp, li);
        float *dw = (float *)malloc(n_in * sizeof(float));
        if (dw == NULL) {
            goto fail;
        }

        for (j = 0; j < n_out; ++j) {
            pl_softai_neuro_neuron *neuron =
                pl_softai_neuro_layer_neuron_at(layer, j);
            float d = deltas[li][j];
            for (k = 0; k < n_in; ++k) {
                dw[k] = self->learning_rate * d * activations[li][k];
            }
            if (pl_softai_neuro_neuron_adjust(
                    neuron, dw, self->learning_rate * d)
                != 0) {
                free(dw);
                goto fail;
            }
        }
        free(dw);
    }

    for (li = 0; li < layer_count; ++li) {
        free(deltas[li]);
    }
    free(deltas);
    return 0;

fail:
    if (deltas != NULL) {
        for (li = 0; li < layer_count; ++li) {
            free(deltas[li]);
        }
        free(deltas);
    }
    return 1;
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
