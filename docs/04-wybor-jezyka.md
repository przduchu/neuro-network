# Wybór języka — stack mieszany (C / C++ / asm / CUDA)

## Twarde założenia

- Własne neurony, wagi, sieci, uczenie — **od zera**.
- **Bez** bibliotek implementujących neurony / warstwy / autograd  
  (PyTorch, TensorFlow, cuDNN, TensorRT, …).
- Intensywne GPU: laptop w LAN z **RTX 4090 16 GB + CUDA**.
- Projekt będzie **wielomodułowy** — nie ograniczamy się do jednego języka.
- Domyślnie **bez cuBLAS**; własne kernele obliczeniowe. cuBLAS tylko po osobnej decyzji.

---

## Odpowiedź krótka

**Tak — można i warto łączyć:**

| Technologia | Pliki | Rola w projekcie |
|-------------|-------|------------------|
| **Czyste C** | `.c` / `.h` | proste, stabilne moduły rdzenia (typy, bufory CPU, format wag, I/O, testy jednostkowe „na surowo”) |
| **C++** | `.cpp` / `.hpp` | większe moduły hosta: orchestracja, konfiguracja, pipeline treningu, organizacja kodu |
| **C++ + asm** | `.cpp` + inline asm / `.s` | hot-pathy CPU (SIMD, ręczne pętle), gdy profilowanie tego wymaga |
| **CUDA C++** | `.cu` / `.cuh` | kernele GPU: forward, backward, update wag, własne matmul/redukcje na 4090 |

To jeden program linkowany razem (`nvcc` / `g++` + obiektówki), nie cztery osobne projekty.

---

## Jak to się składa technicznie

```text
  [moduł C .c/.h]   [moduł C++ .cpp/.hpp]   [moduł CUDA .cu/.cuh]   [asm .s]
           \                |                      |                  /
            \               |                      |                 /
             +------ extern "C" / wspólne nagłówki common ----------+
                                |
                    linker (nvcc lub g++ + cudart)
                                |
                     binary neuro-network (CPU + GPU)
```

### Zasady łączenia (żeby nie było piekła)

1. **Granice ABI w C tam, gdzie się da**  
   Moduły C eksportują API przez `extern "C"` w nagłówkach widzianych z C++/CUDA.
2. **CUDA nie musi znać całego C++**  
   `.cu` woła cienkie host-API; ciężka logika device zostaje w kernelach.
3. **Asm tylko lokalnie**  
   Osobny moduł `cpu_kernels` / `simd` — nie rozsmarowywać asm po całym repo.
4. **Jeden build system**  
   CMake (albo Makefile) z regułami: `C` → `cc`, `C++` → `c++`, `CUDA` → `nvcc`, asm → assembler; final link przez `nvcc` albo `g++` + `cudart`.
5. **Wspólne typy w nagłówkach C-compatible**  
   np. `nn_f32`, `nn_tensor_view`, rozmiary warstw — bez klas w publicznym API między językami.
6. **Compute capability pod 4090**  
   Ada Lovelace → `sm_89` (ustawiane w flagach `nvcc`).

---

## Proponowany podział modułów (elastyczny)

```text
neuro-network/
  modules/
    core_c/           # czyste C: alloc, tensor view, serialize wag, RNG własny
    host_cxx/         # C++: pętla epok, CLI, konfiguracja eksperymentu
    cpu_kernels/      # C/C++ + opcjonalny asm: fallback CPU / referencja
    gpu_cuda/         # CUDA C++: własne kernele sieci na RTX 4090
    common/           # nagłówki współdzielone (C ABI)
  docs/
```

Każdy moduł może rosnąć osobno. Nowe funkcje = nowy moduł albo rozszerzenie istniejącego — **bez blokady „tylko jeden język”**.

### Który język do czego (praktyczna heurystyka)

| Potrzeba | Wybierz |
|----------|---------|
| Prosty, stabilny kontrakt / format pliku / test referencyjny | **C** |
| Orchestracja, większa struktura hosta | **C++** |
| Wyciskanie CPU po profilowaniu | **C++ + asm** (albo asm wołany z C) |
| Liczenie sieci na 4090 | **CUDA C++** |

---

## Hardware / workflow

```text
[stacja deweloperska / Mac]              [laptop LAN: RTX 4090]
  edycja wszystkich modułów      --->      nvcc + cc/c++ build
  git / rsync / ssh                        trening i benchmark GPU
```

- Moduły C/C++/asm da się kompilować także bez GPU (smoke test CPU).
- Moduł CUDA wymaga toolkit + 4090 (albo innej NVIDIA z CUDA).
- Docelowy runtime treningu: maszyna z 4090.

---

## Zakazy nadal aktualne

- żadnych gotowych libek NN / autograd / cuDNN,
- żadnego „przemyconego” PyTorch jako dependency,
- cuBLAS tylko po świadomej decyzji (domyślnie OFF).

Dozwolone: CUDA Runtime, własny kod C/C++/asm/CUDA, libc/libm, własny build.

---

## Werdykt

**Nie ograniczamy się do jednego języka.**  
Stack projektu:

1. **C** — rdzeń i stabilne API między modułami  
2. **C++** — host / większe moduły  
3. **C++ + asm** — opcjonalne przyspieszenia CPU  
4. **CUDA C++** — główne obliczenia sieci na RTX 4090  

Jeden linker, wspólne nagłówki C ABI, osobne katalogi modułów.

Następny krok po akceptacji: szkielet buildu (CMake) z pustymi modułami `core_c`, `host_cxx`, `gpu_cuda` i hello-kernelem na 4090.
