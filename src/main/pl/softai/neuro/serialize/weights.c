#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <pl/softai/neuro/neuron/neuron.h>
#include <pl/softai/neuro/serialize/weights.h>

static const char *layer_activation_id(pl_softai_neuro_layer *layer)
{
    const pl_softai_neuro_neuron *neuron;
    pl_softai_neuro_activation act;
    if (layer == NULL || pl_softai_neuro_layer_neuron_count(layer) == 0U) {
        return NULL;
    }
    neuron = pl_softai_neuro_layer_neuron_at_const(layer, 0);
    act = pl_softai_neuro_neuron_activation(neuron);
    return act.id;
}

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
    /* V2: persist Activation Strategy ids per layer (Factory reconstruction). */
    fprintf(fp, "PLSOFTAI_NEURO_MLP_V2\n");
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
        const char *act_id = layer_activation_id(layer);
        if (act_id == NULL) {
            fclose(fp);
            return 1;
        }
        fprintf(fp, "%s%s", act_id, (li + 1U < layer_count) ? " " : "\n");
    }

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

static int fill_weights_from_file(
    FILE *fp,
    pl_softai_neuro_mlp *mlp,
    const size_t *sizes,
    size_t size_count)
{
    size_t li;
    size_t j;
    size_t k;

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
                return 1;
            }
            old_w = pl_softai_neuro_neuron_weights(neuron);
            deltas = (float *)malloc(n_in * sizeof(float));
            if (deltas == NULL) {
                return 1;
            }
            for (k = 0; k < n_in; ++k) {
                float w;
                if (fscanf(fp, "%f", &w) != 1) {
                    free(deltas);
                    return 1;
                }
                deltas[k] = w - old_w[k];
            }
            if (pl_softai_neuro_neuron_adjust(
                    neuron, deltas, bias - pl_softai_neuro_neuron_bias(neuron))
                != 0) {
                free(deltas);
                return 1;
            }
            free(deltas);
        }
    }
    return 0;
}

static pl_softai_neuro_mlp *load_v2(FILE *fp)
{
    size_t size_count;
    size_t *sizes;
    char **act_ids;
    size_t i;
    size_t li;
    pl_softai_neuro_mlp *mlp;
    pl_softai_neuro_neuron_factory_fn *factories = NULL;

    if (fscanf(fp, "%zu", &size_count) != 1 || size_count < 2U) {
        return NULL;
    }

    sizes = (size_t *)malloc(size_count * sizeof(size_t));
    act_ids = (char **)calloc(size_count - 1U, sizeof(char *));
    if (sizes == NULL || act_ids == NULL) {
        free(sizes);
        free(act_ids);
        return NULL;
    }
    for (i = 0; i < size_count; ++i) {
        if (fscanf(fp, "%zu", &sizes[i]) != 1) {
            goto fail_alloc;
        }
    }
    for (li = 0; li < size_count - 1U; ++li) {
        char id[64];
        if (fscanf(fp, "%63s", id) != 1) {
            goto fail_alloc;
        }
        act_ids[li] = (char *)malloc(strlen(id) + 1U);
        if (act_ids[li] == NULL) {
            goto fail_alloc;
        }
        memcpy(act_ids[li], id, strlen(id) + 1U);
        if (pl_softai_neuro_neuron_factory_for_activation_id(act_ids[li]) == NULL) {
            goto fail_alloc;
        }
    }

    /* Factory Method per layer: V2 stores one activation id per layer, so a
     * mixed network (e.g. create_relu_sigmoid: relu hidden + sigmoid output,
     * ABI 1.4) is rebuilt layer-by-layer through the same factories that
     * created it (issue #4: load used to reject what save had written). */
    factories = (pl_softai_neuro_neuron_factory_fn *)calloc(
        size_count - 1U, sizeof(*factories));
    if (factories == NULL) {
        goto fail_alloc;
    }
    for (li = 0; li < size_count - 1U; ++li) {
        factories[li] = pl_softai_neuro_neuron_factory_for_activation_id(act_ids[li]);
    }
    mlp = pl_softai_neuro_mlp_create_layered(
        sizes, size_count, 1U, factories, NULL, NULL);
    free(factories);
    factories = NULL;
    if (mlp == NULL) {
        goto fail_alloc;
    }
    if (fill_weights_from_file(fp, mlp, sizes, size_count) != 0) {
        pl_softai_neuro_mlp_destroy(mlp);
        mlp = NULL;
        goto fail_alloc;
    }

    for (li = 0; li < size_count - 1U; ++li) {
        free(act_ids[li]);
    }
    free(act_ids);
    free(sizes);
    return mlp;

fail_alloc:
    if (act_ids != NULL) {
        for (li = 0; li < size_count - 1U; ++li) {
            free(act_ids[li]);
        }
    }
    free(act_ids);
    free(sizes);
    return NULL;
}

static pl_softai_neuro_mlp *load_v1(FILE *fp)
{
    size_t size_count;
    size_t *sizes;
    size_t i;
    pl_softai_neuro_mlp *mlp;

    if (fscanf(fp, "%zu", &size_count) != 1 || size_count < 2U) {
        return NULL;
    }

    sizes = (size_t *)malloc(size_count * sizeof(size_t));
    if (sizes == NULL) {
        return NULL;
    }
    for (i = 0; i < size_count; ++i) {
        if (fscanf(fp, "%zu", &sizes[i]) != 1) {
            free(sizes);
            return NULL;
        }
    }

    /* V1 implied sigmoid Activation Strategy. */
    mlp = pl_softai_neuro_mlp_create_sigmoid(sizes, size_count, 1U);
    if (mlp == NULL) {
        free(sizes);
        return NULL;
    }
    if (fill_weights_from_file(fp, mlp, sizes, size_count) != 0) {
        pl_softai_neuro_mlp_destroy(mlp);
        free(sizes);
        return NULL;
    }
    free(sizes);
    return mlp;
}

pl_softai_neuro_mlp *pl_softai_neuro_mlp_load_weights(const char *path)
{
    FILE *fp;
    char magic[64];
    pl_softai_neuro_mlp *mlp;

    if (path == NULL) {
        return NULL;
    }

    fp = fopen(path, "r");
    if (fp == NULL) {
        return NULL;
    }

    if (fscanf(fp, "%63s", magic) != 1) {
        fclose(fp);
        return NULL;
    }

    if (strcmp(magic, "PLSOFTAI_NEURO_MLP_V2") == 0) {
        mlp = load_v2(fp);
    } else if (strcmp(magic, "PLSOFTAI_NEURO_MLP_V1") == 0) {
        mlp = load_v1(fp);
    } else {
        mlp = NULL;
    }

    fclose(fp);
    return mlp;
}
