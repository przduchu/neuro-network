# Automatyczna detekcja GPU

## Cel

System **sam** wykrywa dostępny akcelerator i dobiera mechanizmy — bez ręcznego `sm_89` i bez flip-flagów w logice sieci.

## Dwa poziomy

### 1. Build (CMake)

| Host | Wynik |
|------|--------|
| Brak CUDA toolkit (`nvcc`) | linkowany `gpu_strategy_cuda_absent.c` (Factory Method → NULL) |
| Jest CUDA toolkit | budowany `gpu_strategy_cuda.cu` (concrete Strategy `cuda`) |
| Zawsze | `gpu_strategy_none.c` + `gpu_factory_auto.c` + `gpu_facade.c` |
| Architektury CUDA | auto: `native` (CMake≥3.24) **albo** `nvidia-smi --query-gpu=compute_cap` **albo** zestaw `75;80;86;89;90` |

Skrypt: `cmake/DetectCudaArch.cmake`.

### 2. Runtime (Abstract Factory + Strategy + Facade)

`pl_softai_neuro_gpu_strategy_create_auto()`:

1. Factory Method `try_create_cuda()` — jeśli Strategy użyteczna (`available`),
2. inaczej Factory Method `create_none()`,
3. Facade (`gpu_backend.h` / `gpu_facade.c`) wystawia stabilne API i Adapter Strategy → `pl_softai_neuro_gpu_backend`.

Na Macu bez NVIDIA: probe → `backend_id=none`, `available=0`.

## API

```c
pl_softai_neuro_gpu_device_info info;
pl_softai_neuro_gpu_probe(&info);
/* info.backend_id, info.sm, info.name, ... */

const pl_softai_neuro_gpu_backend *b = pl_softai_neuro_gpu_backend_auto();
b->dense_forward(...);
```

CLI (Command registry):

```bash
./build/neuro_cli devices
```

## GoF

| Wzorzec | Pliki |
|---------|--------|
| **Strategy** | `gpu_strategy.h`, `gpu_strategy_none.c`, `gpu_strategy_cuda.cu` (dense **linear**) |
| **Factory Method** | `create_none`, `try_create_cuda` (+ `cuda_absent` gdy brak toolkit) |
| **Abstract Factory** | `gpu_factory_auto.c` — wybór Strategy bez flip-flagów |
| **Facade (+ Adapter)** | `gpu_facade.c` / publiczne `gpu_backend.h` |
| **Bridge (layer)** | `layer_compute_*` — CPU vs GPU selected at create; Activation Strategy on host |
| **Command** | `host/cli_command.h`, `cli_commands.cpp` — `devices` / `train-xor` / `infer` |

Brak `if (USE_GPU)` w neuronie/MLP — wybór Bridge na składaniu warstwy (`layer_compute_create_auto`).
