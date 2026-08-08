#include <stdlib.h>
#include <string.h>

#include <pl/softai/neuro/mlp/mlp.h>
#include <pl/softai/neuro/neuron/neuron.h>

struct pl_softai_neuro_mlp {
    size_t layer_count;
    pl_softai_neuro_layer **layers;
    float **activations; /* activations[0]=input, then after each layer */
    size_t *activation_sizes;
};

static unsigned lcg_next(unsigned *state)
{
    *state = (*state * 1664525U) + 1013904223U;
    return *state;
}

static float lcg_weight(unsigned *state)
{
    /* ~ Uniform(-0.5, 0.5) */
    return ((float)(lcg_next(state) & 0xFFFFU) / 65535.0f) - 0.5f;
}

pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_sigmoid(
    const size_t *sizes,
    size_t size_count,
    unsigned seed)
{
    pl_softai_neuro_mlp *mlp;
    size_t li;
    unsigned rng = (seed == 0U) ? 1U : seed;

    if (sizes == NULL || size_count < 2U) {
        return NULL;
    }
    for (li = 0; li < size_count; ++li) {
        if (sizes[li] == 0U) {
            return NULL;
        }
    }

    mlp = (pl_softai_neuro_mlp *)calloc(1, sizeof(*mlp));
    if (mlp == NULL) {
        return NULL;
    }

    mlp->layer_count = size_count - 1U;
    mlp->layers = (pl_softai_neuro_layer **)calloc(
        mlp->layer_count, sizeof(pl_softai_neuro_layer *));
    mlp->activation_sizes = (size_t *)calloc(size_count, sizeof(size_t));
    mlp->activations = (float **)calloc(size_count, sizeof(float *));
    if (mlp->layers == NULL || mlp->activation_sizes == NULL
        || mlp->activations == NULL) {
        pl_softai_neuro_mlp_destroy(mlp);
        return NULL;
    }

    for (li = 0; li < size_count; ++li) {
        mlp->activation_sizes[li] = sizes[li];
        mlp->activations[li] = (float *)calloc(sizes[li], sizeof(float));
        if (mlp->activations[li] == NULL) {
            pl_softai_neuro_mlp_destroy(mlp);
            return NULL;
        }
    }

    for (li = 0; li < mlp->layer_count; ++li) {
        size_t in = sizes[li];
        size_t out = sizes[li + 1U];
        size_t n;
        float *weights = (float *)malloc(out * in * sizeof(float));
        float *biases = (float *)malloc(out * sizeof(float));
        if (weights == NULL || biases == NULL) {
            free(weights);
            free(biases);
            pl_softai_neuro_mlp_destroy(mlp);
            return NULL;
        }
        for (n = 0; n < out * in; ++n) {
            weights[n] = lcg_weight(&rng);
        }
        for (n = 0; n < out; ++n) {
            biases[n] = lcg_weight(&rng);
        }
        mlp->layers[li] = pl_softai_neuro_layer_create_sigmoid(
            in, out, weights, biases);
        free(weights);
        free(biases);
        if (mlp->layers[li] == NULL) {
            pl_softai_neuro_mlp_destroy(mlp);
            return NULL;
        }
    }

    return mlp;
}

void pl_softai_neuro_mlp_destroy(pl_softai_neuro_mlp *mlp)
{
    size_t i;

    if (mlp == NULL) {
        return;
    }
    if (mlp->layers != NULL) {
        for (i = 0; i < mlp->layer_count; ++i) {
            pl_softai_neuro_layer_destroy(mlp->layers[i]);
        }
    }
    if (mlp->activations != NULL && mlp->activation_sizes != NULL) {
        for (i = 0; i < mlp->layer_count + 1U; ++i) {
            free(mlp->activations[i]);
        }
    }
    free(mlp->activations);
    free(mlp->activation_sizes);
    free(mlp->layers);
    free(mlp);
}

size_t pl_softai_neuro_mlp_layer_count(const pl_softai_neuro_mlp *mlp)
{
    return mlp == NULL ? 0U : mlp->layer_count;
}

size_t pl_softai_neuro_mlp_input_count(const pl_softai_neuro_mlp *mlp)
{
    if (mlp == NULL || mlp->activation_sizes == NULL) {
        return 0U;
    }
    return mlp->activation_sizes[0];
}

size_t pl_softai_neuro_mlp_output_count(const pl_softai_neuro_mlp *mlp)
{
    if (mlp == NULL || mlp->activation_sizes == NULL) {
        return 0U;
    }
    return mlp->activation_sizes[mlp->layer_count];
}

pl_softai_neuro_layer *pl_softai_neuro_mlp_layer_at(
    pl_softai_neuro_mlp *mlp,
    size_t index)
{
    if (mlp == NULL || index >= mlp->layer_count) {
        return NULL;
    }
    return mlp->layers[index];
}

int pl_softai_neuro_mlp_forward(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    float *outputs,
    size_t output_capacity)
{
    size_t li;
    size_t out_n;

    if (mlp == NULL || inputs == NULL) {
        return 1;
    }
    if (input_count != mlp->activation_sizes[0]) {
        return 1;
    }

    memcpy(mlp->activations[0], inputs, input_count * sizeof(float));

    for (li = 0; li < mlp->layer_count; ++li) {
        size_t n_out = mlp->activation_sizes[li + 1U];
        if (pl_softai_neuro_layer_forward(
                mlp->layers[li],
                mlp->activations[li],
                mlp->activation_sizes[li],
                mlp->activations[li + 1U],
                n_out) != 0) {
            return 1;
        }
    }

    out_n = mlp->activation_sizes[mlp->layer_count];
    if (outputs != NULL) {
        if (output_capacity < out_n) {
            return 1;
        }
        memcpy(outputs, mlp->activations[mlp->layer_count], out_n * sizeof(float));
    }
    return 0;
}

int pl_softai_neuro_mlp_train_sgd(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate)
{
    size_t li;
    size_t j;
    size_t k;
    float **deltas;

    if (mlp == NULL || inputs == NULL || targets == NULL || learning_rate <= 0.0f) {
        return 1;
    }
    if (target_count != pl_softai_neuro_mlp_output_count(mlp)) {
        return 1;
    }
    if (pl_softai_neuro_mlp_forward(mlp, inputs, input_count, NULL, 0) != 0) {
        return 1;
    }

    deltas = (float **)calloc(mlp->layer_count, sizeof(float *));
    if (deltas == NULL) {
        return 1;
    }
    for (li = 0; li < mlp->layer_count; ++li) {
        size_t n = mlp->activation_sizes[li + 1U];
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
        size_t out_i = mlp->layer_count - 1U;
        size_t n_out = mlp->activation_sizes[mlp->layer_count];
        pl_softai_neuro_layer *layer = mlp->layers[out_i];

        for (j = 0; j < n_out; ++j) {
            const pl_softai_neuro_neuron *neuron =
                pl_softai_neuro_layer_neuron_at_const(layer, j);
            pl_softai_neuro_activation act =
                pl_softai_neuro_neuron_activation(neuron);
            float y = mlp->activations[mlp->layer_count][j];
            float h;
            float err = targets[j] - y;
            float gprime;

            if (neuron == NULL || act.derivative == NULL
                || pl_softai_neuro_neuron_net(
                       neuron,
                       mlp->activations[out_i],
                       mlp->activation_sizes[out_i],
                       &h) != 0) {
                goto fail;
            }
            gprime = act.derivative(y, h, act.ctx);
            deltas[out_i][j] = err * gprime;
        }
    }

    /* Hidden layers */
    for (li = mlp->layer_count - 1U; li > 0U; --li) {
        size_t n_here = mlp->activation_sizes[li];
        size_t n_next = mlp->activation_sizes[li + 1U];
        pl_softai_neuro_layer *layer = mlp->layers[li - 1U];
        pl_softai_neuro_layer *next = mlp->layers[li];

        for (j = 0; j < n_here; ++j) {
            const pl_softai_neuro_neuron *neuron =
                pl_softai_neuro_layer_neuron_at_const(layer, j);
            pl_softai_neuro_activation act =
                pl_softai_neuro_neuron_activation(neuron);
            float y = mlp->activations[li][j];
            float h;
            float sum = 0.0f;
            float gprime;

            if (neuron == NULL || act.derivative == NULL
                || pl_softai_neuro_neuron_net(
                       neuron,
                       mlp->activations[li - 1U],
                       mlp->activation_sizes[li - 1U],
                       &h) != 0) {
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

    /* Weight updates */
    for (li = 0; li < mlp->layer_count; ++li) {
        size_t n_out = mlp->activation_sizes[li + 1U];
        size_t n_in = mlp->activation_sizes[li];
        pl_softai_neuro_layer *layer = mlp->layers[li];
        float *dw = (float *)malloc(n_in * sizeof(float));
        if (dw == NULL) {
            goto fail;
        }

        for (j = 0; j < n_out; ++j) {
            pl_softai_neuro_neuron *neuron =
                pl_softai_neuro_layer_neuron_at(layer, j);
            float d = deltas[li][j];
            for (k = 0; k < n_in; ++k) {
                dw[k] = learning_rate * d * mlp->activations[li][k];
            }
            if (pl_softai_neuro_neuron_adjust(
                    neuron, dw, learning_rate * d) != 0) {
                free(dw);
                goto fail;
            }
        }
        free(dw);
    }

    for (li = 0; li < mlp->layer_count; ++li) {
        free(deltas[li]);
    }
    free(deltas);
    return 0;

fail:
    if (deltas != NULL) {
        for (li = 0; li < mlp->layer_count; ++li) {
            free(deltas[li]);
        }
        free(deltas);
    }
    return 1;
}
