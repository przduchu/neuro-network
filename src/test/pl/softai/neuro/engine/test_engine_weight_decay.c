#include <math.h>
#include <stdio.h>
#include <string.h>

#include <pl/softai/neuro/engine/engine.h>

/**
 * ABI 1.5 reference test: decoupled weight decay Command.
 *
 * Net [1,1]: y = sigmoid(w*x + b), so logit(y(1)) - logit(y(0)) == w and
 * logit(y(0)) == b. After weight_decay(rate):
 *   1. b unchanged  (biases excluded from decay),
 *   2. w scaled by exactly (1 - rate),
 *   3. rate 0 is a no-op, rate < 0 and rate >= 1 are errors.
 */

static float logitf_(float p)
{
    return logf(p / (1.0f - p));
}

int main(void)
{
    const size_t sizes[2] = {1, 1};
    const float x0 = 0.0f;
    const float x1 = 1.0f;
    pl_softai_neuro_engine *engine;
    float y0a = 0.0f;
    float y1a = 0.0f;
    float y0b = 0.0f;
    float y1b = 0.0f;
    float w_before;
    float w_after;
    float b_before;
    float b_after;

    if (strcmp(pl_softai_neuro_engine_abi_version(), "1.5.0") != 0) {
        fprintf(stderr, "FAIL: abi version %s != 1.5.0\n",
                pl_softai_neuro_engine_abi_version());
        return 1;
    }

    engine = pl_softai_neuro_engine_create(sizes, 2, 4242U);
    if (engine == NULL) {
        fprintf(stderr, "FAIL: create\n");
        return 1;
    }

    if (pl_softai_neuro_engine_forward(engine, &x0, 1, &y0a, 1) != 0
        || pl_softai_neuro_engine_forward(engine, &x1, 1, &y1a, 1) != 0) {
        fprintf(stderr, "FAIL: forward before\n");
        return 1;
    }
    b_before = logitf_(y0a);
    w_before = logitf_(y1a) - b_before;

    /* 3. contract edges */
    if (pl_softai_neuro_engine_weight_decay(engine, 0.0f) != 0) {
        fprintf(stderr, "FAIL: rate 0 must be no-op success\n");
        return 1;
    }
    if (pl_softai_neuro_engine_weight_decay(engine, -0.1f) == 0
        || pl_softai_neuro_engine_weight_decay(engine, 1.0f) == 0) {
        fprintf(stderr, "FAIL: invalid rates must error\n");
        return 1;
    }
    if (pl_softai_neuro_engine_forward(engine, &x1, 1, &y1b, 1) != 0
        || fabsf(y1b - y1a) > 1e-7f) {
        fprintf(stderr, "FAIL: failed decay calls must not mutate weights\n");
        return 1;
    }

    /* 1+2. decay halves the weight, leaves the bias */
    if (pl_softai_neuro_engine_weight_decay(engine, 0.5f) != 0) {
        fprintf(stderr, "FAIL: decay rc\n");
        return 1;
    }
    if (pl_softai_neuro_engine_forward(engine, &x0, 1, &y0b, 1) != 0
        || pl_softai_neuro_engine_forward(engine, &x1, 1, &y1b, 1) != 0) {
        fprintf(stderr, "FAIL: forward after\n");
        return 1;
    }
    b_after = logitf_(y0b);
    w_after = logitf_(y1b) - b_after;

    if (fabsf(b_after - b_before) > 1e-5f) {
        fprintf(stderr, "FAIL: bias changed %f -> %f\n",
                (double)b_before, (double)b_after);
        return 1;
    }
    if (fabsf(w_after - 0.5f * w_before) > 1e-5f) {
        fprintf(stderr, "FAIL: weight %f -> %f (expected %f)\n",
                (double)w_before, (double)w_after,
                (double)(0.5f * w_before));
        return 1;
    }

    pl_softai_neuro_engine_destroy(engine);
    printf("OK test_engine_weight_decay\n");
    return 0;
}
