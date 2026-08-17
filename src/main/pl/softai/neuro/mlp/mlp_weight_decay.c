#include <stdlib.h>

#include <pl/softai/neuro/mlp/mlp.h>
#include <pl/softai/neuro/neuron/neuron.h>

/**
 * Command (GoF): decoupled weight decay (L2 shrink) over every connection
 * weight in the MLP: w <- w * (1 - rate). Biases are left untouched
 * (standard practice — decaying biases shifts calibration, not capacity).
 *
 * Separate Command from the loss-gradient Commands: consumers COMPOSE a
 * regularized step as train_* followed by weight_decay(lr * lambda)
 * (AdamW-style decoupling) — no lambda flip-flag inside SGD/BCE.
 * rate semantics: 0.0 == no-op success, [0,1) valid, otherwise error.
 */
int pl_softai_neuro_mlp_weight_decay(pl_softai_neuro_mlp *mlp, float rate)
{
    size_t layer_count;
    size_t li;
    size_t j;
    size_t k;

    if (mlp == NULL || rate < 0.0f || rate >= 1.0f) {
        return 1;
    }
    if (rate == 0.0f) {
        return 0; /* explicit no-op, mirrors the weighted w=0 contract */
    }

    layer_count = pl_softai_neuro_mlp_layer_count(mlp);
    for (li = 0; li < layer_count; ++li) {
        pl_softai_neuro_layer *layer = pl_softai_neuro_mlp_layer_at(mlp, li);
        size_t n_out = pl_softai_neuro_layer_neuron_count(layer);

        for (j = 0; j < n_out; ++j) {
            pl_softai_neuro_neuron *neuron =
                pl_softai_neuro_layer_neuron_at(layer, j);
            const float *w = pl_softai_neuro_neuron_weights(neuron);
            size_t n_in = pl_softai_neuro_neuron_input_count(neuron);
            float *dw;

            if (neuron == NULL || w == NULL || n_in == 0U) {
                return 1;
            }
            dw = (float *)malloc(n_in * sizeof(float));
            if (dw == NULL) {
                return 1;
            }
            for (k = 0; k < n_in; ++k) {
                dw[k] = -rate * w[k];
            }
            if (pl_softai_neuro_neuron_adjust(neuron, dw, 0.0f) != 0) {
                free(dw);
                return 1;
            }
            free(dw);
        }
    }
    return 0;
}
