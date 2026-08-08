# Architektura modułów (C + C++ + asm + CUDA)

## Cel

Umożliwić różne technologie w jednym projekcie bez chaosu zależności i bez gotowych bibliotek NN.

## Pakiet SoftAI

Root pakietu: **`pl.softai.neuro`**.  
Szczegóły ścieżek, namespace i prefiksów C: [09-pakiet-pl-softai-neuro.md](09-pakiet-pl-softai-neuro.md).

## Moduły startowe

| Moduł | Pakiet | Język | Odpowiedzialność |
|-------|--------|-------|------------------|
| `common` | `pl.softai.neuro.common` | nagłówki C | wspólne typy, kody błędów, layout buforów |
| `core_c` | `pl.softai.neuro.neuron` | C | sztuczny neuron, strategie aktywacji, fabryki; później warstwy |
| `host_cxx` | `pl.softai.neuro.host` | C++ | CLI, konfiguracja, pętla treningu, staging danych |
| `cpu_kernels` | `pl.softai.neuro.cpu` | C/C++ (+ asm) | referencyjna implementacja CPU, opcjonalne SIMD/asm |
| `gpu_cuda` | `pl.softai.neuro.gpu` | CUDA C++ | własne kernele na RTX 4090 |

## Kontrakty między językami

- Publiczne API między modułami: **C linkage** (`extern "C"`), prefiks `pl_softai_neuro_`.
- Include path: `#include <pl/softai/neuro/...>`
- C++ / CUDA: `namespace pl::softai::neuro::...`
- Asm eksportuje symbole wołane z C/C++ (`extern "C"`), bez przechodzenia klasami przez granicę.

## Zależności (dozwolone)

```text
host_cxx  → core_c, gpu_cuda, (cpu_kernels)
gpu_cuda  → common, (opcjonalnie core_c host helpers)
cpu_kernels → common
core_c → common
```

Żaden moduł nie ciągnie zewnętrznej libki NN.

## Build (docelowo)

- CMake z `enable_language(C CXX CUDA)` + reguły na pliki asm.
- Flagi CUDA pod 4090: arch `sm_89`.
- Target główny linkuje wszystkie moduły w jeden binary / kilka narzędzi (`train`, `bench`, `cpu_ref`).
- `target_include_directories` wskazuje `modules/*/include`, żeby działało `#include <pl/softai/neuro/...>`.
