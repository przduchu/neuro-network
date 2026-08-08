# Organizacja pakietu: `pl.softai.neuro`

## Konwencja SoftAI

We wszystkich projektach SoftAI stosowany jest pakiet bazowy **`pl.softai`**.  
Ten projekt używa:

```text
pl.softai.neuro
```

Dotyczy to układu katalogów, przestrzeni nazw C++, prefiksów symboli C oraz przyszłych bindingów (Python/Java), żeby nazewnictwo było spójne z resztą ekosystemu SoftAI.

---

## Mapowanie na języki

| Środowisko | Forma |
|------------|--------|
| Pakiet (logiczny) | `pl.softai.neuro` |
| Katalogi źródeł / include | `pl/softai/neuro/...` |
| C++ / CUDA (host/device C++) | `namespace pl::softai::neuro { ... }` |
| Czyste C (publiczne ABI) | prefiks `pl_softai_neuro_` |
| Asm (symbole eksportowane) | ten sam prefiks C ABI, `extern "C"` |
| Python (gdy kiedyś binding) | `pl.softai.neuro` |
| Java (gdy kiedyś binding) | `pl.softai.neuro` |

Podpakiety (modułowe), bez flip-flagów — osobne obszary odpowiedzialności:

| Podpakiet | Rola | Moduł build |
|-----------|------|-------------|
| `pl.softai.neuro.common` | typy, błędy, layout | `common` |
| `pl.softai.neuro.core` | neuron, fabryki, strategie aktywacji (C) | `core_c` |
| `pl.softai.neuro.host` | orchestracja, CLI, trening (C++) | `host_cxx` |
| `pl.softai.neuro.cpu` | kernele CPU / asm | `cpu_kernels` |
| `pl.softai.neuro.gpu` | kernele CUDA | `gpu_cuda` |

---

## Układ katalogów w repo

```text
neuro-network/
  docs/
  modules/
    common/
      include/pl/softai/neuro/common/
      src/pl/softai/neuro/common/
    core_c/
      include/pl/softai/neuro/core/
        neuron.h
        activation.h
      src/pl/softai/neuro/core/
        neuron.c
        neuron_factory.c
        activation_step.c
        activation_sigmoid.c
      tests/
        test_neuron_forward.c
    host_cxx/
      include/pl/softai/neuro/host/
      src/pl/softai/neuro/host/
    cpu_kernels/
      include/pl/softai/neuro/cpu/
      src/pl/softai/neuro/cpu/
    gpu_cuda/
      include/pl/softai/neuro/gpu/
      src/pl/softai/neuro/gpu/
```

Include w kodzie:

```c
#include <pl/softai/neuro/core/neuron.h>
```

```cpp
#include <pl/softai/neuro/host/....hpp>
namespace pl::softai::neuro {
namespace host {
  // ...
}
}
```

---

## Prefiks C ABI (przykład neuronu)

Zamiast krótkiego `nn_*` w publicznym API używamy pakietu SoftAI:

```c
typedef struct pl_softai_neuro_neuron pl_softai_neuro_neuron;

pl_softai_neuro_neuron *
pl_softai_neuro_neuron_create_step(size_t n, const float *weights, float bias);

pl_softai_neuro_neuron *
pl_softai_neuro_neuron_create_sigmoid(size_t n, const float *weights, float bias);

float
pl_softai_neuro_neuron_forward(const pl_softai_neuro_neuron *neuron,
                               const float *inputs,
                               size_t input_count);

void
pl_softai_neuro_neuron_destroy(pl_softai_neuro_neuron *neuron);
```

Wewnątrz plików `.c` wolno używać krótkich nazw lokalnych (`static`); **eksportowane** symbole trzymają prefiks `pl_softai_neuro_`.

W C++ opakowania mogą być krótsze w namespace:

```cpp
namespace pl::softai::neuro::core {
  // cienkie RAII nad C ABI, bez flip-flagów
}
```

---

## Zasady

1. Nowy kod trafia pod `pl/softai/neuro/...`, nie do „płaskiego” `include/nn_*.h`.
2. Publiczne symbole C: zawsze `pl_softai_neuro_...`.
3. C++: zawsze w `pl::softai::neuro` (ew. podnamespace modułu).
4. GoF i brak flip-flagów bez zmian — patrz [07-zasady-gof-i-flagi.md](07-zasady-gof-i-flagi.md).
5. Szczegóły neuronu: [08-jak-robimy-neuron.md](08-jak-robimy-neuron.md) (nazwy API = ten pakiet).

## Status

Konwencja pakietu obowiązuje od tej chwili dla całej organizacji kodu `neuro-network`.
