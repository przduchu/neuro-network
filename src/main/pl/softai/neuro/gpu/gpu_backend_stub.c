#include <string.h>

#include <pl/softai/neuro/gpu/gpu_backend.h>

static int stub_dense_forward(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    const float *inputs,
    float *outputs)
{
    if (input_count == 0U || neuron_count == 0U || weights_row_major == NULL
        || biases == NULL || inputs == NULL || outputs == NULL) {
        return 1;
    }
    return 2;
}

static pl_softai_neuro_gpu_backend g_stub_backend;

static void stub_init(void)
{
    memset(&g_stub_backend, 0, sizeof(g_stub_backend));
    g_stub_backend.info.available = 0;
    g_stub_backend.info.device_index = -1;
    g_stub_backend.info.device_count = 0;
    g_stub_backend.info.recommended_threads = 0;
    strncpy(g_stub_backend.info.name, "none", sizeof(g_stub_backend.info.name) - 1U);
    strncpy(g_stub_backend.info.backend_id, "none", sizeof(g_stub_backend.info.backend_id) - 1U);
    g_stub_backend.dense_forward = stub_dense_forward;
}

const pl_softai_neuro_gpu_backend *pl_softai_neuro_gpu_backend_auto(void)
{
    static int ready = 0;
    if (!ready) {
        stub_init();
        ready = 1;
    }
    return &g_stub_backend;
}

void pl_softai_neuro_gpu_probe(pl_softai_neuro_gpu_device_info *out)
{
    const pl_softai_neuro_gpu_backend *backend = pl_softai_neuro_gpu_backend_auto();
    if (out == NULL) {
        return;
    }
    *out = backend->info;
}

int pl_softai_neuro_gpu_is_available(void)
{
    return pl_softai_neuro_gpu_backend_auto()->info.available;
}

int pl_softai_neuro_gpu_dense_forward(
    size_t input_count,
    size_t neuron_count,
    const float *weights_row_major,
    const float *biases,
    const float *inputs,
    float *outputs)
{
    return pl_softai_neuro_gpu_backend_auto()->dense_forward(
        input_count,
        neuron_count,
        weights_row_major,
        biases,
        inputs,
        outputs);
}
