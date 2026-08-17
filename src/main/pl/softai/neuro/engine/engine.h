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

/**
 * Factory Method (ABI 1.4): hidden ReLU + sigmoid output classifier MLP,
 * He-uniform init on hidden layers, Xavier-uniform on the output. Same
 * float-vector contract; pair with train_bce* for probability targets.
 */
pl_softai_neuro_engine *pl_softai_neuro_engine_create_relu(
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
 * Width of the last hidden layer (embedding dim for forward_embed).
 * 0 when the net has no hidden layer. (ABI 1.3+)
 */
size_t pl_softai_neuro_engine_hidden_dim(const pl_softai_neuro_engine *engine);

/**
 * Forward, then copy the last hidden layer activations (the learned
 * representation) into out[hidden_dim]. Consumers may use it as an embedding
 * for similarity grouping of inputs; the engine stays domain-free.
 * Fails when the net has no hidden layer or out_capacity < hidden_dim.
 * Returns 0 on success. (ABI 1.3+)
 */
int pl_softai_neuro_engine_forward_embed(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    float *out,
    size_t out_capacity);

/**
 * One weighted SGD train step — separate Command from plain train_sgd
 * (per-example importance is an explicit contract, not a mode of SGD).
 * weight: 1.0 == plain SGD, 0.0 == no-op success, < 0 == error.
 * Returns 0 on success. (ABI 1.3+)
 */
int pl_softai_neuro_engine_train_sgd_weighted(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight);

/**
 * One BCE train step (ABI 1.4). Contract: sigmoid output layer, targets in
 * [0,1]. Output delta is (t - y) — saturation-free, better-calibrated P
 * than squared error. Separate Command from train_sgd (no loss flip-flag).
 * Returns 0 on success.
 */
int pl_softai_neuro_engine_train_bce(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    const float *targets,
    size_t target_count,
    float learning_rate);

/**
 * Decoupled weight decay (ABI 1.5): shrink every connection weight by
 * w <- w*(1-rate); biases untouched. Separate Command — compose after any
 * train step for an L2-regularized update (rate = learning_rate * lambda).
 * rate: 0.0 no-op success, [0,1) valid, otherwise error. Returns 0 on success.
 */
int pl_softai_neuro_engine_weight_decay(
    pl_softai_neuro_engine *engine,
    float rate);

/**
 * One weighted BCE train step (ABI 1.4) — Decorator over train_bce with the
 * weighted-SGD weight contract: 1.0 plain, 0.0 no-op success, < 0 error.
 * Returns 0 on success.
 */
int pl_softai_neuro_engine_train_bce_weighted(
    pl_softai_neuro_engine *engine,
    const float *x,
    size_t x_count,
    const float *targets,
    size_t target_count,
    float learning_rate,
    float weight);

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
