# Architektura modułów (C + C++ + asm + CUDA)

## Cel

Umożliwić różne technologie w jednym projekcie bez chaosu zależności i bez gotowych bibliotek NN.

## Moduły startowe

| Moduł | Język | Odpowiedzialność |
|-------|-------|------------------|
| `common` | nagłówki C | wspólne typy, kody błędów, layout buforów |
| `core_c` | C | pamięć, widoki tensorów, zapis/odczyt wag, RNG |
| `host_cxx` | C++ | CLI, konfiguracja, pętla treningu, staging danych |
| `cpu_kernels` | C/C++ (+ asm) | referencyjna implementacja CPU, opcjonalne SIMD/asm |
| `gpu_cuda` | CUDA C++ | własne kernele na RTX 4090 |

## Kontrakty między językami

- Publiczne API między modułami: **C linkage** (`extern "C"`).
- C++ i CUDA mogą mieć bogatsze wnętrze, ale na granicy modułu wystawiają C API.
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
