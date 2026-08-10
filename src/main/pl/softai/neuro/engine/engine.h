#ifndef PL_SOFTAI_NEURO_ENGINE_ENGINE_H
#define PL_SOFTAI_NEURO_ENGINE_ENGINE_H

#include <stddef.h>

#include <pl/softai/neuro/engine/engine_version.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Facade (GoF): domain-free numeric engine over MLP.
 * Contract for external adapters: float vectors only — no ticker/domain types.
 *
 * Package: pl.softai.neuro.engine
 * ABI: PL_SOFTAI_NEURO_ENGINE_ABI_VERSION (see engine_version.h)
 * See docs/13-engine-abi.md
 */
typedef struct pl_softai_neuro_engine pl_softai_neuro_engine;

/** Returns static ABI version string (e.g. "1.0.0"). */
const char *pl_softai_neuro_engine_abi_version(void);

/**
 * Factory Method: sigmoid MLP with given layer sizes.
 * sizes: [input, h1, ..., output], size_count >= 2.
 */
pl_softai_neuro_engine *pl_softai_neuro_engine_create(
    const size_t *sizes,
    size_t size_count,
    unsigned seed);

void pl_softai_neuro_engine_destroy(pl_softai_neuro_engine *engine);

size_t pl_softai_neuro_engine_input_dim(const pl_softai_neuro_engine *engine);
size_t pl_softai_neuro_engine_output_dim(const pl_softai_neuro_engine *engine);

/**
 * Forward: x[input_dim] -> y[output_dim].
 * Returns 0 on success.
 */
int pl_softai_neuro_engine_forward(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    float *y,
    size_t y_capacity);

/**
 * One SGD train step (Command under the hood).
 * Returns 0 on success.
 */
int pl_softai_neuro_engine_train_sgd(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    const float *targets,
    size_t target_count,
    float learning_rate);

/**
 * Batch SGD: row-major x_batch[n_samples * input_dim], targets[n_samples * output_dim].
 * Facade over sequential train_sgd steps (Bridge point for future fused kernels).
 * Returns 0 on success.
 */
int pl_softai_neuro_engine_train_sgd_batch(
    pl_softai_neuro_engine *engine,
    const float *x_batch,
    size_t n_samples,
    size_t input_dim,
    const float *targets,
    size_t output_dim,
    float learning_rate);

/**
 * Momentum SGD velocity buffer (Factory Method). Must match engine topology.
 * Separate type from plain train_sgd — adapters choose which Command to call.
 */
typedef struct pl_softai_neuro_momentum_state pl_softai_neuro_momentum_state;

pl_softai_neuro_momentum_state *pl_softai_neuro_engine_momentum_state_create(
    const pl_softai_neuro_engine *engine);

void pl_softai_neuro_engine_momentum_state_destroy(
    pl_softai_neuro_momentum_state *state);

/**
 * One classical momentum-SGD step: v ← μ·v + η·grad; w ← w + v.
 * Returns 0 on success.
 */
int pl_softai_neuro_engine_train_sgd_momentum(
    pl_softai_neuro_engine *engine,
    pl_softai_neuro_momentum_state *state,
    const float *x,
    size_t x_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float momentum);

int pl_softai_neuro_engine_save(
    const pl_softai_neuro_engine *engine,
    const char *path);

pl_softai_neuro_engine *pl_softai_neuro_engine_load(const char *path);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_ENGINE_ENGINE_H */
