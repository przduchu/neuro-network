#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <pl/softai/neuro/mlp/mlp.h>
#include <pl/softai/neuro/serialize/weights.h>

static void usage(const char *argv0)
{
    std::fprintf(stderr,
                 "Usage:\n"
                 "  %s train-xor [--epochs N] [--out PATH]\n"
                 "  %s infer --weights PATH --x a b\n",
                 argv0,
                 argv0);
}

static int cmd_train_xor(int argc, char **argv)
{
    int epochs = 4000;
    const char *out = "xor_mlp.weights";
    size_t sizes[3] = {2, 4, 1};
    pl_softai_neuro_mlp *mlp;
    const float xs[4][2] = {
        {0.f, 0.f}, {0.f, 1.f}, {1.f, 0.f}, {1.f, 1.f}};
    const float ys[4] = {0.f, 1.f, 1.f, 0.f};
    int e;
    int s;

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) {
            epochs = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out = argv[++i];
        }
    }

    mlp = pl_softai_neuro_mlp_create_sigmoid(sizes, 3, 42U);
    if (mlp == nullptr) {
        std::fprintf(stderr, "failed to create mlp\n");
        return 1;
    }

    for (e = 0; e < epochs; ++e) {
        for (s = 0; s < 4; ++s) {
            if (pl_softai_neuro_mlp_train_sgd(
                    mlp, xs[s], 2, &ys[s], 1, 0.5f)
                != 0) {
                std::fprintf(stderr, "train step failed\n");
                pl_softai_neuro_mlp_destroy(mlp);
                return 1;
            }
        }
    }

    for (s = 0; s < 4; ++s) {
        float y = 0.f;
        pl_softai_neuro_mlp_forward(mlp, xs[s], 2, &y, 1);
        std::printf("xor(%g,%g) -> %g\n", xs[s][0], xs[s][1], y);
    }

    if (pl_softai_neuro_mlp_save_weights(mlp, out) != 0) {
        std::fprintf(stderr, "save failed: %s\n", out);
        pl_softai_neuro_mlp_destroy(mlp);
        return 1;
    }
    std::printf("saved %s\n", out);
    pl_softai_neuro_mlp_destroy(mlp);
    return 0;
}

static int cmd_infer(int argc, char **argv)
{
    const char *path = nullptr;
    float x[2] = {0.f, 0.f};
    float y = 0.f;
    pl_softai_neuro_mlp *mlp;

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--weights") == 0 && i + 1 < argc) {
            path = argv[++i];
        } else if (std::strcmp(argv[i], "--x") == 0 && i + 2 < argc) {
            x[0] = std::strtof(argv[++i], nullptr);
            x[1] = std::strtof(argv[++i], nullptr);
        }
    }
    if (path == nullptr) {
        usage(argv[0]);
        return 1;
    }

    mlp = pl_softai_neuro_mlp_load_weights(path);
    if (mlp == nullptr) {
        std::fprintf(stderr, "load failed: %s\n", path);
        return 1;
    }
    if (pl_softai_neuro_mlp_forward(mlp, x, 2, &y, 1) != 0) {
        pl_softai_neuro_mlp_destroy(mlp);
        return 1;
    }
    std::printf("%g\n", y);
    pl_softai_neuro_mlp_destroy(mlp);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }
    if (std::strcmp(argv[1], "train-xor") == 0) {
        return cmd_train_xor(argc, argv);
    }
    if (std::strcmp(argv[1], "infer") == 0) {
        return cmd_infer(argc, argv);
    }
    usage(argv[0]);
    return 1;
}
