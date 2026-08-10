#include <stdlib.h>
#include <string.h>

#include <pl/softai/neuro/mlp/mlp_internal.h>
#include <pl/softai/neuro/mlp/mlp_momentum.h>
#include <pl/softai/neuro/neuron/neuron.h>

struct pl_softai_neuro_momentum_state {
    size_t layer_count;
    size_t *n_in;
    size_t *n_out;
    float **v_w; /* [li] length n_out[li] * n_in[li] */
    float **v_b; /* [li] length n_out[li] */
};

pl_softai_neuro_momentum_state *pl_softai_neuro_momentum_state_create(
    const pl_softai_neuro_mlp *mlp)
{
    pl_softai_neuro_momentum_state *st;
    size_t layer_count;
    size_t li;
    size_t *activation_sizes;

    if (mlp == NULL) {
        return NULL;
    }
    layer_count = pl_softai_neuro_mlp_layer_count(mlp);
    if (layer_count == 0U) {
        return NULL;
    }
    /* Cast away const for internal size accessors (read-only use). */
    activation_sizes = pl_softai_neuro_mlp_activation_sizes((pl_softai_neuro_mlp *)mlp);
    if (activation_sizes == NULL) {
        return NULL;
    }

    st = (pl_softai_neuro_momentum_state *)calloc(1, sizeof(*st));
    if (st == NULL) {
        return NULL;
    }
    st->layer_count = layer_count;
    st->n_in = (size_t *)calloc(layer_count, sizeof(size_t));
    st->n_out = (size_t *)calloc(layer_count, sizeof(size_t));
    st->v_w = (float **)calloc(layer_count, sizeof(float *));
    st->v_b = (float **)calloc(layer_count, sizeof(float *));
    if (st->n_in == NULL || st->n_out == NULL || st->v_w == NULL || st->v_b == NULL) {
        pl_softai_neuro_momentum_state_destroy(st);
        return NULL;
    }
    for (li = 0; li < layer_count; ++li) {
        size_t nin = activation_sizes[li];
        size_t nout = activation_sizes[li + 1U];
        st->n_in[li] = nin;
        st->n_out[li] = nout;
        st->v_w[li] = (float *)calloc(nout * nin, sizeof(float));
        st->v_b[li] = (float *)calloc(nout, sizeof(float));
        if (st->v_w[li] == NULL || st->v_b[li] == NULL) {
            pl_softai_neuro_momentum_state_destroy(st);
            return NULL;
        }
    }
    return st;
}

void pl_softai_neuro_momentum_state_destroy(pl_softai_neuro_momentum_state *state)
{
    size_t li;
    if (state == NULL) {
        return;
    }
    if (state->v_w != NULL && state->n_in != NULL && state->n_out != NULL) {
        for (li = 0; li < state->layer_count; ++li) {
            free(state->v_w[li]);
            free(state->v_b[li]);
        }
    }
    free(state->v_w);
    free(state->v_b);
    free(state->n_in);
    free(state->n_out);
    free(state);
}

static int state_matches_mlp(
    const pl_softai_neuro_momentum_state *state,
    const pl_softai_neuro_mlp *mlp)
{
    size_t li;
    size_t *activation_sizes;
    if (state == NULL || mlp == NULL) {
        return 0;
    }
    if (state->layer_count != pl_softai_neuro_mlp_layer_count(mlp)) {
        return 0;
    }
    activation_sizes = pl_softai_neuro_mlp_activation_sizes((pl_softai_neuro_mlp *)mlp);
    if (activation_sizes == NULL) {
        return 0;
    }
    for (li = 0; li < state->layer_count; ++li) {
        if (state->n_in[li] != activation_sizes[li]
            || state->n_out[li] != activation_sizes[li + 1U]) {
            return 0;
        }
    }
    return 1;
}

int pl_softai_neuro_mlp_train_sgd_momentum(
    pl_softai_neuro_mlp *mlp,
    pl_softai_neuro_momentum_state *state,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float momentum)
{
    float **activations;
    size_t *activation_sizes;
    size_t layer_count;
    size_t li;
    size_t j;
    size_t k;
    float **deltas;

    if (mlp == NULL || state == NULL || inputs == NULL || targets == NULL) {
        return 1;
    }
    if (learning_rate <= 0.0f || momentum < 0.0f || momentum >= 1.0f) {
        return 1;
    }
    if (!state_matches_mlp(state, mlp)) {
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

    /* Output deltas */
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
            float err = targets[j] - y;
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

    /* Hidden deltas */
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

    /* Momentum weight updates (optimizer Strategy leaf) */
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
            float *vw = state->v_w[li] + (j * n_in);
            float *vb = &state->v_b[li][j];
            float db;

            for (k = 0; k < n_in; ++k) {
                float g = learning_rate * d * activations[li][k];
                vw[k] = momentum * vw[k] + g;
                dw[k] = vw[k];
            }
            db = momentum * (*vb) + learning_rate * d;
            *vb = db;
            if (pl_softai_neuro_neuron_adjust(neuron, dw, db) != 0) {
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
