#include <pl/softai/neuro/mlp/mlp_internal.h>

/**
 * Learned-representation accessor: forward pass, then expose the LAST hidden
 * layer activations. Consumers use it as an embedding for similarity grouping
 * of inputs — the engine stays domain-free (float vectors in, floats out).
 */
size_t pl_softai_neuro_mlp_hidden_count(const pl_softai_neuro_mlp *mlp)
{
    size_t layer_count;
    size_t *sizes;

    if (mlp == NULL) {
        return 0U;
    }
    layer_count = pl_softai_neuro_mlp_layer_count(mlp);
    if (layer_count < 2U) {
        return 0U; /* [input, output] net: no hidden layer to expose */
    }
    sizes = pl_softai_neuro_mlp_activation_sizes((pl_softai_neuro_mlp *)mlp);
    if (sizes == NULL) {
        return 0U;
    }
    return sizes[layer_count - 1U];
}

int pl_softai_neuro_mlp_forward_hidden(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    float *out,
    size_t out_capacity)
{
    size_t hidden;
    size_t layer_count;
    float **activations;
    size_t i;

    hidden = pl_softai_neuro_mlp_hidden_count(mlp);
    if (hidden == 0U || out == NULL || out_capacity < hidden) {
        return 1;
    }
    if (pl_softai_neuro_mlp_forward(mlp, inputs, input_count, NULL, 0) != 0) {
        return 1;
    }
    layer_count = pl_softai_neuro_mlp_layer_count(mlp);
    activations = pl_softai_neuro_mlp_activations(mlp);
    if (activations == NULL || activations[layer_count - 1U] == NULL) {
        return 1;
    }
    for (i = 0U; i < hidden; ++i) {
        out[i] = activations[layer_count - 1U][i];
    }
    return 0;
}
