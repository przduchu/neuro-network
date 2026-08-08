#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <pl/softai/neuro/gpu/gpu_backend.h>
#include <pl/softai/neuro/host/cli_command.h>
#include <pl/softai/neuro/mlp/mlp.h>
#include <pl/softai/neuro/serialize/weights.h>

static int cmd_devices(int argc, char **argv)
{
    pl_softai_neuro_gpu_device_info info;
    (void)argc;
    (void)argv;
    pl_softai_neuro_gpu_probe(&info);
    std::printf("backend=%s\n", info.backend_id);
    std::printf("available=%d\n", info.available);
    std::printf("device_count=%d\n", info.device_count);
    std::printf("device_index=%d\n", info.device_index);
    std::printf("name=%s\n", info.name);
    std::printf("sm=%d (%d.%d)\n", info.sm, info.compute_major, info.compute_minor);
    std::printf(
        "total_memory_bytes=%llu\n",
        (unsigned long long)info.total_memory_bytes);
    std::printf("recommended_threads=%d\n", info.recommended_threads);
    return 0;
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
            if (pl_softai_neuro_mlp_train_sgd(mlp, xs[s], 2, &ys[s], 1, 0.5f) != 0) {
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
        std::fprintf(stderr, "infer requires --weights PATH\n");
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

static const pl_softai_neuro_cli_command g_commands[] = {
    {"devices", "Probe GPU backend (Factory/Strategy)", cmd_devices},
    {"train-xor", "Train XOR MLP and save weights", cmd_train_xor},
    {"infer", "Run forward from saved weights", cmd_infer},
};

extern "C" const pl_softai_neuro_cli_command *pl_softai_neuro_cli_commands(size_t *out_count)
{
    if (out_count != nullptr) {
        *out_count = sizeof(g_commands) / sizeof(g_commands[0]);
    }
    return g_commands;
}

extern "C" const pl_softai_neuro_cli_command *pl_softai_neuro_cli_command_find(const char *name)
{
    size_t i;
    size_t n = 0;
    const pl_softai_neuro_cli_command *commands = pl_softai_neuro_cli_commands(&n);
    if (name == nullptr) {
        return nullptr;
    }
    for (i = 0; i < n; ++i) {
        if (std::strcmp(commands[i].name, name) == 0) {
            return &commands[i];
        }
    }
    return nullptr;
}
