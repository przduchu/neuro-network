# Architektura modułów (C + C++ + asm + CUDA)

## Cel

Umożliwić różne technologie w jednym projekcie bez chaosu zależności i bez gotowych bibliotek NN.

## Pakiet SoftAI i layout źródeł

Root pakietu: **`pl.softai.neuro`**.  
Źródła: **`src/main`**, testy: **`src/test`**.

- [09-pakiet-pl-softai-neuro.md](09-pakiet-pl-softai-neuro.md)
- [10-organizacja-src-i-branche.md](10-organizacja-src-i-branche.md)

## Moduły logiczne (pakiety)

| Pakiet | Język | Odpowiedzialność | Path |
|--------|-------|------------------|------|
| `pl.softai.neuro.common` | C | typy, błędy, layout | `src/main/pl/softai/neuro/common/` |
| `pl.softai.neuro.neuron` | C | neuron, aktywacje, uczenie | `src/main/pl/softai/neuro/neuron/` |
| `pl.softai.neuro.layer` | C | warstwa N neuronów (Composite) | `src/main/pl/softai/neuro/layer/` |
| `pl.softai.neuro.mlp` | C | MLP + backprop | `src/main/pl/softai/neuro/mlp/` |
| `pl.softai.neuro.serialize` | C | wagi plikowe | `src/main/pl/softai/neuro/serialize/` |
| `pl.softai.neuro.host` | C++ | CLI | `src/main/pl/softai/neuro/host/` |
| `pl.softai.neuro.cpu` | C (+ NEON) | dot product | `src/main/pl/softai/neuro/cpu/` |
| `pl.softai.neuro.gpu` | CUDA / none (Strategy+Factory+Facade) | dense linear | `src/main/pl/softai/neuro/gpu/` |
| `pl.softai.neuro.layer` compute | Bridge CPU/GPU | layer forward | `layer_compute_*.c` |
| `pl.softai.neuro.engine` | Facade ABI (float[] only) | create/forward/train/save | `engine/` |

## Kontrakty między językami

- Publiczne API: **C linkage** (`extern "C"`), prefiks `pl_softai_neuro_`.
- Include: `#include <pl/softai/neuro/...>` z rootem `src/main`.
- C++ / CUDA: `namespace pl::softai::neuro::...`
- Asm: symbole C ABI.

## Zależności (dozwolone)

```text
host  → neuron, gpu, (cpu)
gpu   → common, (neuron helpers)
cpu   → common
neuron → common (gdy powstanie)
```

Żaden moduł nie ciągnie zewnętrznej libki NN.

## Build

- CMake: `enable_language(C CXX CUDA)` + asm gdy potrzeba.
- CUDA arch pod 4090: `sm_89`.
- `target_include_directories(... src/main)`.
