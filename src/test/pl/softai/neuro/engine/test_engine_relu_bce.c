#include <math.h>
#include <stdio.h>
#include <string.h>

#include <pl/softai/neuro/engine/engine.h>

/**
 * ABI 1.4 reference test: create_relu (hidden ReLU + sigmoid output,
 * He/Xavier init) + BCE train Commands.
 *
 * 1. ABI version is 1.4.0.
 * 2. create_relu output lies in (0,1) (sigmoid head).
 * 3. forward_embed of create_relu is non-negative (ReLU hidden).
 * 4. BCE on XOR with a DEEP net [2,16,8,1] converges — depth must not kill
 *    the gradient (historical sigmoid-hidden nets degraded with depth).
 * 5. train_bce_weighted: w=0 is an exact no-op; w=1 matches plain BCE.
 */

static int nearly_equal(float a, float b, float eps)
{
    return fabsf(a - b) <= eps;
}

int main(void)
{
    const size_t deep_sizes[4] = {2, 16, 8, 1};
    const float xor_x[4][2] = {
        {0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}};
    const float xor_t[4] = {0.0f, 1.0f, 1.0f, 0.0f};
    pl_softai_neuro_engine *engine;
    pl_softai_neuro_engine *twin_a;
    pl_softai_neuro_engine *twin_b;
    float y = 0.0f;
    float ya = 0.0f;
    float yb = 0.0f;
    float embed[16];
    size_t i;
    int epoch;

    if (strcmp(pl_softai_neuro_engine_abi_version(), "1.4.0") != 0) {
        fprintf(stderr, "FAIL: abi version %s != 1.4.0\n",
                pl_softai_neuro_engine_abi_version());
        return 1;
    }

    engine = pl_softai_neuro_engine_create_relu(deep_sizes, 4, 12345U);
    if (engine == NULL) {
        fprintf(stderr, "FAIL: create_relu returned NULL\n");
        return 1;
    }

    /* 2. sigmoid head range + 3. ReLU hidden non-negative */
    for (i = 0; i < 4; ++i) {
        if (pl_softai_neuro_engine_forward(engine, xor_x[i], 2, &y, 1) != 0) {
            fprintf(stderr, "FAIL: forward rc\n");
            return 1;
        }
        if (!(y > 0.0f && y < 1.0f)) {
            fprintf(stderr, "FAIL: output %f outside (0,1)\n", (double)y);
            return 1;
        }
    }
    if (pl_softai_neuro_engine_forward_embed(engine, xor_x[1], 2, embed, 16)
        != 0) {
        fprintf(stderr, "FAIL: forward_embed rc\n");
        return 1;
    }
    if (pl_softai_neuro_engine_hidden_dim(engine) != 8U) {
        fprintf(stderr, "FAIL: hidden_dim != 8\n");
        return 1;
    }
    for (i = 0; i < 8; ++i) {
        if (embed[i] < 0.0f) {
            fprintf(stderr, "FAIL: relu hidden activation < 0\n");
            return 1;
        }
    }

    /* 4. deep ReLU + BCE learns XOR */
    for (epoch = 0; epoch < 4000; ++epoch) {
        for (i = 0; i < 4; ++i) {
            if (pl_softai_neuro_engine_train_bce(
                    engine, xor_x[i], 2, &xor_t[i], 1, 0.1f)
                != 0) {
                fprintf(stderr, "FAIL: train_bce rc\n");
                return 1;
            }
        }
    }
    for (i = 0; i < 4; ++i) {
        if (pl_softai_neuro_engine_forward(engine, xor_x[i], 2, &y, 1) != 0) {
            fprintf(stderr, "FAIL: forward rc after train\n");
            return 1;
        }
        if (fabsf(y - xor_t[i]) >= 0.3f) {
            fprintf(stderr,
                    "FAIL: deep relu+bce xor[%zu]=%f target=%f\n",
                    i, (double)y, (double)xor_t[i]);
            return 1;
        }
    }
    pl_softai_neuro_engine_destroy(engine);

    /* 5. weighted BCE: w=0 no-op, w=1 == plain */
    twin_a = pl_softai_neuro_engine_create_relu(deep_sizes, 4, 777U);
    twin_b = pl_softai_neuro_engine_create_relu(deep_sizes, 4, 777U);
    if (twin_a == NULL || twin_b == NULL) {
        fprintf(stderr, "FAIL: twin create\n");
        return 1;
    }
    if (pl_softai_neuro_engine_forward(twin_a, xor_x[1], 2, &ya, 1) != 0
        || pl_softai_neuro_engine_forward(twin_b, xor_x[1], 2, &yb, 1) != 0
        || !nearly_equal(ya, yb, 1e-7f)) {
        fprintf(stderr, "FAIL: twins differ before training\n");
        return 1;
    }
    if (pl_softai_neuro_engine_train_bce_weighted(
            twin_a, xor_x[1], 2, &xor_t[1], 1, 0.1f, 0.0f)
        != 0) {
        fprintf(stderr, "FAIL: weighted w=0 rc\n");
        return 1;
    }
    if (pl_softai_neuro_engine_forward(twin_a, xor_x[1], 2, &y, 1) != 0
        || !nearly_equal(y, ya, 1e-7f)) {
        fprintf(stderr, "FAIL: w=0 was not a no-op\n");
        return 1;
    }
    if (pl_softai_neuro_engine_train_bce_weighted(
            twin_a, xor_x[1], 2, &xor_t[1], 1, 0.1f, 1.0f)
        != 0
        || pl_softai_neuro_engine_train_bce(
               twin_b, xor_x[1], 2, &xor_t[1], 1, 0.1f)
            != 0) {
        fprintf(stderr, "FAIL: weighted w=1 / plain rc\n");
        return 1;
    }
    if (pl_softai_neuro_engine_forward(twin_a, xor_x[1], 2, &ya, 1) != 0
        || pl_softai_neuro_engine_forward(twin_b, xor_x[1], 2, &yb, 1) != 0
        || !nearly_equal(ya, yb, 1e-7f)) {
        fprintf(stderr, "FAIL: w=1 differs from plain BCE\n");
        return 1;
    }
    pl_softai_neuro_engine_destroy(twin_a);
    pl_softai_neuro_engine_destroy(twin_b);

    printf("OK test_engine_relu_bce\n");
    return 0;
}
