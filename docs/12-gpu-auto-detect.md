# Automatyczna detekcja GPU

## Cel

System **sam** wykrywa dostępny akcelerator i dobiera mechanizmy — bez ręcznego `sm_89` i bez flip-flagów w logice sieci.

## Dwa poziomy

### 1. Build (CMake)

| Host | Wynik |
|------|--------|
| Brak CUDA toolkit (`nvcc`) | linkowany `gpu_backend_stub.c`, backend runtime = `none` |
| Jest CUDA toolkit | budowany `gpu_dense_forward.cu` |
| Architektury CUDA | auto: `native` (CMake≥3.24) **albo** `nvidia-smi --query-gpu=compute_cap` **albo** zestaw `75;80;86;89;90` |

Skrypt: `cmake/DetectCudaArch.cmake`.

### 2. Runtime (Factory + Strategy)

`pl_softai_neuro_gpu_backend_auto()`:

1. probe urządzeń CUDA (jeśli zbudowano z CUDA),
2. wybiera GPU z największą VRAM,
3. zapisuje `name`, `sm` (np. 89 dla RTX 4090), pamięć, `recommended_threads`,
4. wystawia Strategy `dense_forward` dostosowaną do tych parametrów.

Na Macu bez NVIDIA: probe → `backend_id=none`, `available=0`.

## API

```c
pl_softai_neuro_gpu_device_info info;
pl_softai_neuro_gpu_probe(&info);
/* info.backend_id, info.sm, info.name, ... */

const pl_softai_neuro_gpu_backend *b = pl_softai_neuro_gpu_backend_auto();
b->dense_forward(...);
```

CLI:

```bash
./build/neuro_cli devices
```

## GoF

- **Factory**: `gpu_backend_auto` składa backend pod wykryty sprzęt.
- **Strategy**: osobne implementacje `none` (stub) vs `cuda` (`.cu`).
- Brak `if (USE_GPU)` w neuronie/MLP — wybór na granicy GPU Bridge.
