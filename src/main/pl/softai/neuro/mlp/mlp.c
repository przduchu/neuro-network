#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <pl/softai/neuro/mlp/mlp.h>
#include <pl/softai/neuro/mlp/mlp_train.h>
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

/**
 * Generalized creator: per-layer Activation Strategy factories and per-layer
 * uniform init limits (weights/biases ~ Uniform(-limit, limit)).
 * weight_limits NULL → legacy Uniform(-0.5, 0.5) on every layer (bit-exact
 * with the historical LCG sequence, so old factories stay reproducible).
 */
pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_layered(
    const size_t *sizes,
    size_t size_count,
    unsigned seed,
    const pl_softai_neuro_neuron_factory_fn *factories,
    const float *weight_limits,
    const pl_softai_neuro_layer_compute *compute)
{
    pl_softai_neuro_mlp *mlp;
    size_t li;
    unsigned rng = (seed == 0U) ? 1U : seed;

    if (sizes == NULL || size_count < 2U || factories == NULL) {
        return NULL;
    }
    for (li = 0; li + 1U < size_count; ++li) {
        if (factories[li] == NULL) {
            return NULL;
        }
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
        /* scale 1.0 reproduces the historical Uniform(-0.5, 0.5) exactly */
        float scale = (weight_limits == NULL)
            ? 1.0f
            : (weight_limits[li] / 0.5f);
        float *weights = (float *)malloc(out * in * sizeof(float));
        float *biases = (float *)malloc(out * sizeof(float));
        if (weights == NULL || biases == NULL) {
            free(weights);
            free(biases);
            pl_softai_neuro_mlp_destroy(mlp);
            return NULL;
        }
        for (n = 0; n < out * in; ++n) {
            weights[n] = lcg_weight(&rng) * scale;
        }
        for (n = 0; n < out; ++n) {
            biases[n] = lcg_weight(&rng) * scale;
        }
        mlp->layers[li] = pl_softai_neuro_layer_create_dense_with_compute(
            in, out, weights, biases, factories[li], compute);
        free(weights);
        free(biases);
        if (mlp->layers[li] == NULL) {
            pl_softai_neuro_mlp_destroy(mlp);
            return NULL;
        }
    }

    return mlp;
}

pl_softai_neuro_mlp *pl_softai_neuro_mlp_create(
    const size_t *sizes,
    size_t size_count,
    unsigned seed,
    pl_softai_neuro_neuron_factory_fn neuron_factory,
    const pl_softai_neuro_layer_compute *compute)
{
    pl_softai_neuro_neuron_factory_fn *factories;
    pl_softai_neuro_mlp *mlp;
    size_t li;

    if (sizes == NULL || size_count < 2U || neuron_factory == NULL) {
        return NULL;
    }
    factories = (pl_softai_neuro_neuron_factory_fn *)calloc(
        size_count - 1U, sizeof(*factories));
    if (factories == NULL) {
        return NULL;
    }
    for (li = 0; li + 1U < size_count; ++li) {
        factories[li] = neuron_factory;
    }
    mlp = pl_softai_neuro_mlp_create_layered(
        sizes, size_count, seed, factories, NULL, compute);
    free(factories);
    return mlp;
}

/**
 * Factory Method: hidden ReLU + sigmoid output, He-uniform init on hidden
 * layers (limit sqrt(6/fan_in)) and Xavier-uniform on the sigmoid output
 * (limit sqrt(6/(fan_in+fan_out))) — the ABI 1.4 classifier recipe.
 */
pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_relu_sigmoid(
    const size_t *sizes,
    size_t size_count,
    unsigned seed)
{
    pl_softai_neuro_neuron_factory_fn *factories;
    float *limits;
    pl_softai_neuro_mlp *mlp;
    size_t li;

    if (sizes == NULL || size_count < 2U) {
        return NULL;
    }
    factories = (pl_softai_neuro_neuron_factory_fn *)calloc(
        size_count - 1U, sizeof(*factories));
    limits = (float *)calloc(size_count - 1U, sizeof(*limits));
    if (factories == NULL || limits == NULL) {
        free(factories);
        free(limits);
        return NULL;
    }
    for (li = 0; li + 1U < size_count; ++li) {
        float fan_in = (float)sizes[li];
        if (li + 2U == size_count) {
            factories[li] = pl_softai_neuro_neuron_create_sigmoid;
            limits[li] = sqrtf(6.0f / (fan_in + (float)sizes[li + 1U]));
        } else {
            factories[li] = pl_softai_neuro_neuron_create_relu;
            limits[li] = sqrtf(6.0f / fan_in);
        }
    }
    mlp = pl_softai_neuro_mlp_create_layered(
        sizes, size_count, seed, factories, limits, NULL);
    free(factories);
    free(limits);
    return mlp;
}

pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_sigmoid(
    const size_t *sizes,
    size_t size_count,
    unsigned seed)
{
    return pl_softai_neuro_mlp_create(
        sizes,
        size_count,
        seed,
        pl_softai_neuro_neuron_create_sigmoid,
        NULL);
}

pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_tanh(
    const size_t *sizes,
    size_t size_count,
    unsigned seed)
{
    return pl_softai_neuro_mlp_create(
        sizes,
        size_count,
        seed,
        pl_softai_neuro_neuron_create_tanh,
        NULL);
}

pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_relu(
    const size_t *sizes,
    size_t size_count,
    unsigned seed)
{
    return pl_softai_neuro_mlp_create(
        sizes,
        size_count,
        seed,
        pl_softai_neuro_neuron_create_relu,
        NULL);
}

pl_softai_neuro_mlp *pl_softai_neuro_mlp_create_auto(
    const size_t *sizes,
    size_t size_count,
    unsigned seed,
    pl_softai_neuro_neuron_factory_fn neuron_factory)
{
    return pl_softai_neuro_mlp_create(
        sizes,
        size_count,
        seed,
        neuron_factory,
        pl_softai_neuro_layer_compute_create_auto());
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

/* Internal accessors for train Template Method (same translation unit family). */
float **pl_softai_neuro_mlp_activations(pl_softai_neuro_mlp *mlp)
{
    return mlp == NULL ? NULL : mlp->activations;
}

size_t *pl_softai_neuro_mlp_activation_sizes(pl_softai_neuro_mlp *mlp)
{
    return mlp == NULL ? NULL : mlp->activation_sizes;
}

int pl_softai_neuro_mlp_train_sgd(
    pl_softai_neuro_mlp *mlp,
    const float *inputs,
    size_t input_count,
    const float *targets,
    size_t target_count,
    float learning_rate)
{
    pl_softai_neuro_mlp_train_command command =
        pl_softai_neuro_mlp_train_command_sgd(
            mlp, inputs, input_count, targets, target_count, learning_rate);
    if (command.execute == NULL) {
        return 1;
    }
    return command.execute(&command);
}
