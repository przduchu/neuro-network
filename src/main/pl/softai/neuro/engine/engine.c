#include <stdlib.h>

#include <pl/softai/neuro/engine/engine.h>
#include <pl/softai/neuro/mlp/mlp.h>
#include <pl/softai/neuro/mlp/mlp_momentum.h>
#include <pl/softai/neuro/serialize/weights.h>

struct pl_softai_neuro_engine {
    pl_softai_neuro_mlp *mlp;
};

const char *pl_softai_neuro_engine_abi_version(void)
{
    return PL_SOFTAI_NEURO_ENGINE_ABI_VERSION;
}

static pl_softai_neuro_engine *engine_wrap_mlp(pl_softai_neuro_mlp *mlp)
{
    pl_softai_neuro_engine *engine;

    if (mlp == NULL) {
        return NULL;
    }
    engine = (pl_softai_neuro_engine *)malloc(sizeof(*engine));
    if (engine == NULL) {
        pl_softai_neuro_mlp_destroy(mlp);
        return NULL;
    }
    engine->mlp = mlp;
    return engine;
}

pl_softai_neuro_engine *pl_softai_neuro_engine_create(
    const size_t *sizes,
    size_t size_count,
    unsigned seed)
{
    return engine_wrap_mlp(
        pl_softai_neuro_mlp_create_sigmoid(sizes, size_count, seed));
}

pl_softai_neuro_engine *pl_softai_neuro_engine_create_relu(
    const size_t *sizes,
    size_t size_count,
    unsigned seed)
{
    return engine_wrap_mlp(
        pl_softai_neuro_mlp_create_relu_sigmoid(sizes, size_count, seed));
}

void pl_softai_neuro_engine_destroy(pl_softai_neuro_engine *engine)
{
    if (engine == NULL) {
        return;
    }
    pl_softai_neuro_mlp_destroy(engine->mlp);
    free(engine);
}

size_t pl_softai_neuro_engine_input_dim(const pl_softai_neuro_engine *engine)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 0U;
    }
    return pl_softai_neuro_mlp_input_count(engine->mlp);
}

size_t pl_softai_neuro_engine_output_dim(const pl_softai_neuro_engine *engine)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 0U;
    }
    return pl_softai_neuro_mlp_output_count(engine->mlp);
}

int pl_softai_neuro_engine_forward(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    float *y,
    size_t y_capacity)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 1;
    }
    return pl_softai_neuro_mlp_forward(engine->mlp, x, x_count, y, y_capacity);
}

int pl_softai_neuro_engine_train_sgd(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    const float *targets,
    size_t target_count,
    float learning_rate)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 1;
    }
    return pl_softai_neuro_mlp_train_sgd(
        engine->mlp, x, x_count, targets, target_count, learning_rate);
}

size_t pl_softai_neuro_engine_hidden_dim(const pl_softai_neuro_engine *engine)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 0U;
    }
    return pl_softai_neuro_mlp_hidden_count(engine->mlp);
}

int pl_softai_neuro_engine_forward_embed(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    float *out,
    size_t out_capacity)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 1;
    }
    return pl_softai_neuro_mlp_forward_hidden(
        engine->mlp, x, x_count, out, out_capacity);
}

int pl_softai_neuro_engine_train_sgd_weighted(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 1;
    }
    return pl_softai_neuro_mlp_train_sgd_weighted(
        engine->mlp, x, x_count, targets, target_count, learning_rate, weight);
}

int pl_softai_neuro_engine_train_bce(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    const float *targets,
    size_t target_count,
    float learning_rate)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 1;
    }
    return pl_softai_neuro_mlp_train_bce(
        engine->mlp, x, x_count, targets, target_count, learning_rate);
}

int pl_softai_neuro_engine_train_bce_weighted(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 1;
    }
    return pl_softai_neuro_mlp_train_bce_weighted(
        engine->mlp, x, x_count, targets, target_count, learning_rate,
        weight);
}

int pl_softai_neuro_engine_weight_decay(
    pl_softai_neuro_engine *engine,
    float rate)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 1;
    }
    return pl_softai_neuro_mlp_weight_decay(engine->mlp, rate);
}

int pl_softai_neuro_engine_train_sgd_batch(
    pl_softai_neuro_engine *engine,
    const float *x_batch,
    size_t n_samples,
    size_t input_dim,
    const float *targets,
    size_t output_dim,
    float learning_rate)
{
    size_t i;
    int rc;

    if (engine == NULL || engine->mlp == NULL || x_batch == NULL || targets == NULL) {
        return 1;
    }
    if (n_samples == 0U || input_dim == 0U || output_dim == 0U) {
        return 1;
    }
    if (pl_softai_neuro_mlp_input_count(engine->mlp) != input_dim) {
        return 1;
    }
    if (pl_softai_neuro_mlp_output_count(engine->mlp) != output_dim) {
        return 1;
    }

    for (i = 0U; i < n_samples; ++i) {
        rc = pl_softai_neuro_mlp_train_sgd(
            engine->mlp,
            x_batch + (i * input_dim),
            input_dim,
            targets + (i * output_dim),
            output_dim,
            learning_rate);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

pl_softai_neuro_momentum_state *pl_softai_neuro_engine_momentum_state_create(
    const pl_softai_neuro_engine *engine)
{
    if (engine == NULL || engine->mlp == NULL) {
        return NULL;
    }
    return pl_softai_neuro_momentum_state_create(engine->mlp);
}

void pl_softai_neuro_engine_momentum_state_destroy(
    pl_softai_neuro_momentum_state *state)
{
    pl_softai_neuro_momentum_state_destroy(state);
}

int pl_softai_neuro_engine_train_sgd_momentum(
    pl_softai_neuro_engine *engine,
    pl_softai_neuro_momentum_state *state,
    const float *x,
    size_t x_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float momentum)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 1;
    }
    return pl_softai_neuro_mlp_train_sgd_momentum(
        engine->mlp,
        state,
        x,
        x_count,
        targets,
        target_count,
        learning_rate,
        momentum);
}

int pl_softai_neuro_engine_save(
    const pl_softai_neuro_engine *engine,
    const char *path)
{
    if (engine == NULL || engine->mlp == NULL) {
        return 1;
    }
    return pl_softai_neuro_mlp_save_weights(engine->mlp, path);
}

pl_softai_neuro_engine *pl_softai_neuro_engine_load(const char *path)
{
    pl_softai_neuro_engine *engine;
    pl_softai_neuro_mlp *mlp;

    mlp = pl_softai_neuro_mlp_load_weights(path);
    if (mlp == NULL) {
        return NULL;
    }

    engine = (pl_softai_neuro_engine *)malloc(sizeof(*engine));
    if (engine == NULL) {
        pl_softai_neuro_mlp_destroy(mlp);
        return NULL;
    }
    engine->mlp = mlp;
    return engine;
}
