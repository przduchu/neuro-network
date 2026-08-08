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
| [docs/09-pakiet-pl-softai-neuro.md](docs/09-pakiet-pl-softai-neuro.md) | Pakiet SoftAI: **`pl.softai.neuro`** |

## Założenia

- Własne neurony i sieci — od zera.
- Bez bibliotek implementujących neurony / sieci / autograd (w tym bez cuDNN).
- GPU-first: **CUDA** na laptopie w LAN z **RTX 4090 16 GB**.
- Wielomodułowo: **czyste C**, **C++**, **C++/asm**, **CUDA C++** — według potrzeby modułu.
- Pakiet / namespace: **`pl.softai.neuro`** (katalogi `pl/softai/neuro/...`, C ABI `pl_softai_neuro_`).
- Granice między językami przez stabilne **C ABI**.
- Start implementacji: **1 neuron, forward na CPU w C**; CUDA dopiero po stabilnym kontrakcie.
- **Żadnych flip-flagów**; warianty przez **wzorce GoF** (w C/asm — organizacja analogiczna do GoF).

## Status

Plan startu + opis neuronu + pakiet SoftAI.  
Następny krok: implementacja neuronu forward w `modules/core_c/` (`pl/softai/neuro/core/`).
