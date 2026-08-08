# neuro-network

Prywatny projekt do budowy sieci neuronowych „od podstaw”: neuron → sieć → uczenie → rozbudowa.

## Dokumentacja (z analizy PDF/RAR)

| Plik | Temat |
|------|--------|
| [docs/00-zrodla.md](docs/00-zrodla.md) | Jakie materiały z Downloads zostały przeanalizowane |
| [docs/01-czym-sa-sieci-neuronowe.md](docs/01-czym-sa-sieci-neuronowe.md) | Na czym polegają sieci neuronowe |
| [docs/02-zasady.md](docs/02-zasady.md) | Pięć podstaw: węzeł, łączność, propagacja, uczenie, embedding |
| [docs/03-uczenie-i-rozbudowa.md](docs/03-uczenie-i-rozbudowa.md) | Uczenie i dodawanie funkcjonalności |
| [docs/04-wybor-jezyka.md](docs/04-wybor-jezyka.md) | Stack mieszany: **C + C++ + asm + CUDA C++** |
| [docs/05-architektura-modulow.md](docs/05-architektura-modulow.md) | Podział modułów i kontrakty ABI |
| [docs/06-plan-startu.md](docs/06-plan-startu.md) | **Od czego zaczynamy:** pojedynczy neuron (CPU/C) |
| [docs/07-zasady-gof-i-flagi.md](docs/07-zasady-gof-i-flagi.md) | **GoF + zero flip-flagów** (w C/asm: analog GoF) |
| [docs/08-jak-robimy-neuron.md](docs/08-jak-robimy-neuron.md) | **Jak robimy neuron:** model, GoF, API C, pliki |
| [docs/09-pakiet-pl-softai-neuro.md](docs/09-pakiet-pl-softai-neuro.md) | Pakiet SoftAI: **`pl.softai.neuro`** / **`...neuron`** |

## Założenia

- Własne neurony i sieci — od zera.
- Bez bibliotek implementujących neurony / sieci / autograd (w tym bez cuDNN).
- GPU-first: **CUDA** na laptopie w LAN z **RTX 4090 16 GB**.
- Wielomodułowo: **czyste C**, **C++**, **C++/asm**, **CUDA C++** — według potrzeby modułu.
- Pakiet: **`pl.softai.neuro`**, domena neuronu: **`pl.softai.neuro.neuron`** (nie ogólne `entity`).
- Granice między językami przez stabilne **C ABI** (`pl_softai_neuro_`).
- **Żadnych flip-flagów**; warianty przez **wzorce GoF** (w C/asm — organizacja analogiczna do GoF).

## Build (neuron)

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

## Status

Neuron: forward + uczenie (perceptron / delta, Command + Strategy) w `pl.softai.neuro.neuron`.  
Następny krok: warstwa N neuronów.
