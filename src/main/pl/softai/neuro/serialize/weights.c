#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <pl/softai/neuro/neuron/neuron.h>
#include <pl/softai/neuro/serialize/weights.h>

int pl_softai_neuro_mlp_save_weights(
    const pl_softai_neuro_mlp *mlp,
    const char *path)
{
    FILE *fp;
    size_t li;
    size_t j;
    size_t k;
    size_t layer_count;

    if (mlp == NULL || path == NULL) {
        return 1;
    }

    fp = fopen(path, "w");
    if (fp == NULL) {
        return 1;
    }

    layer_count = pl_softai_neuro_mlp_layer_count(mlp);
    fprintf(fp, "PLSOFTAI_NEURO_MLP_V1\n");
    fprintf(fp, "%zu\n", layer_count + 1U);
    fprintf(fp, "%zu", pl_softai_neuro_mlp_input_count((pl_softai_neuro_mlp *)mlp));
    for (li = 0; li < layer_count; ++li) {
        pl_softai_neuro_layer *layer =
            pl_softai_neuro_mlp_layer_at((pl_softai_neuro_mlp *)mlp, li);
        fprintf(fp, " %zu", pl_softai_neuro_layer_neuron_count(layer));
    }
    fprintf(fp, "\n");

    for (li = 0; li < layer_count; ++li) {
        pl_softai_neuro_layer *layer =
            pl_softai_neuro_mlp_layer_at((pl_softai_neuro_mlp *)mlp, li);
        size_t n_out = pl_softai_neuro_layer_neuron_count(layer);
        size_t n_in = pl_softai_neuro_layer_input_count(layer);

        for (j = 0; j < n_out; ++j) {
            const pl_softai_neuro_neuron *neuron =
                pl_softai_neuro_layer_neuron_at_const(layer, j);
            const float *w = pl_softai_neuro_neuron_weights(neuron);
            fprintf(fp, "%.9g", pl_softai_neuro_neuron_bias(neuron));
            for (k = 0; k < n_in; ++k) {
                fprintf(fp, " %.9g", w[k]);
            }
            fprintf(fp, "\n");
        }
    }

    fclose(fp);
    return 0;
}

pl_softai_neuro_mlp *pl_softai_neuro_mlp_load_weights(const char *path)
{
    FILE *fp;
    char magic[64];
    size_t size_count;
    size_t *sizes;
    size_t i;
    size_t li;
    size_t j;
    size_t k;
    pl_softai_neuro_mlp *mlp;

    if (path == NULL) {
        return NULL;
    }

    fp = fopen(path, "r");
    if (fp == NULL) {
        return NULL;
    }

    if (fscanf(fp, "%63s", magic) != 1
        || strcmp(magic, "PLSOFTAI_NEURO_MLP_V1") != 0) {
        fclose(fp);
        return NULL;
    }
    if (fscanf(fp, "%zu", &size_count) != 1 || size_count < 2U) {
        fclose(fp);
        return NULL;
    }

    sizes = (size_t *)malloc(size_count * sizeof(size_t));
    if (sizes == NULL) {
        fclose(fp);
        return NULL;
    }
    for (i = 0; i < size_count; ++i) {
        if (fscanf(fp, "%zu", &sizes[i]) != 1) {
            free(sizes);
            fclose(fp);
            return NULL;
        }
    }

    mlp = pl_softai_neuro_mlp_create_sigmoid(sizes, size_count, 1U);
    if (mlp == NULL) {
        free(sizes);
        fclose(fp);
        return NULL;
    }

    for (li = 0; li < size_count - 1U; ++li) {
        pl_softai_neuro_layer *layer = pl_softai_neuro_mlp_layer_at(mlp, li);
        size_t n_out = sizes[li + 1U];
        size_t n_in = sizes[li];

        for (j = 0; j < n_out; ++j) {
            pl_softai_neuro_neuron *neuron =
                pl_softai_neuro_layer_neuron_at(layer, j);
            float bias;
            float *deltas;
            const float *old_w;

            if (fscanf(fp, "%f", &bias) != 1) {
                goto fail;
            }
            old_w = pl_softai_neuro_neuron_weights(neuron);
            deltas = (float *)malloc(n_in * sizeof(float));
            if (deltas == NULL) {
                goto fail;
            }
            for (k = 0; k < n_in; ++k) {
                float w;
                if (fscanf(fp, "%f", &w) != 1) {
                    free(deltas);
                    goto fail;
                }
                deltas[k] = w - old_w[k];
            }
            if (pl_softai_neuro_neuron_adjust(
                    neuron, deltas, bias - pl_softai_neuro_neuron_bias(neuron))
                != 0) {
                free(deltas);
                goto fail;
            }
            free(deltas);
        }
    }

    free(sizes);
    fclose(fp);
    return mlp;

fail:
    free(sizes);
    fclose(fp);
    pl_softai_neuro_mlp_destroy(mlp);
    return NULL;
}
