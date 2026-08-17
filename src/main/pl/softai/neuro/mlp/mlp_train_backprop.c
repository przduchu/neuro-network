#include <stdlib.h>

#include <pl/softai/neuro/mlp/mlp_internal.h>
#include <pl/softai/neuro/mlp/mlp_train_backprop.h>
#include <pl/softai/neuro/neuron/neuron.h>

/**
 * Template Method (GoF) skeleton for one online backprop step:
 *   forward → output deltas (hook) → hidden deltas → apply updates.
 * Extracted from the SGD Command so loss variants (MSE, BCE) share one
 * canonical backprop and differ only in the output-delta Strategy.
 */
int pl_softai_neuro_mlp_train_backprop_step(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    pl_softai_neuro_output_delta_fn output_delta)
{
    float **activations;
    size_t *activation_sizes;
    size_t layer_count;
    size_t li;
    size_t j;
    size_t k;
    float **deltas;

    if (mlp == NULL || inputs == NULL || targets == NULL
        || learning_rate <= 0.0f || output_delta == NULL) {
        return 1;
    }

    layer_count = pl_softai_neuro_mlp_layer_count(mlp);
    activations = pl_softai_neuro_mlp_activations(mlp);
    activation_sizes = pl_softai_neuro_mlp_activation_sizes(mlp);
    if (activations == NULL || activation_sizes == NULL || layer_count == 0U) {
        return 1;
    }
    if (target_count != pl_softai_neuro_mlp_output_count(mlp)) {
        return 1;
    }
    if (pl_softai_neuro_mlp_forward(mlp, inputs, input_count, NULL, 0) != 0) {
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

    /* Output layer deltas via hook */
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
            deltas[out_i][j] = output_delta(targets[j], y, gprime);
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
                dw[k] = learning_rate * d * activations[li][k];
            }
            if (pl_softai_neuro_neuron_adjust(
                    neuron, dw, learning_rate * d)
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
