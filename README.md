# neuro-network

Prywatny projekt do budowy sieci neuronowych „od podstaw”: neuron → sieć → uczenie → rozbudowa.

## Słowa kluczowe

SoftAI, neuro-network, pl.softai.neuro, sieć neuronowa, sieci neuronowe, neural network, neural network from scratch, deep learning, machine learning, uczenie maszynowe, neuron, MLP, multilayer perceptron, backpropagation, propagacja wsteczna, trening, training, inferencja, inference, C, C++, assembler, NEON, CUDA, GPU, RTX, cmake, ctest, ABI, facade, from scratch, od zera, bez PyTorch, bez TensorFlow, bez cuDNN, bez autograd, no framework, gang of four, GoF.

## Layout

```text
src/main/pl/softai/neuro/...   # kod produkcyjny (pakiety SoftAI)
src/test/pl/softai/neuro/...   # testy (te same pakiety)
docs/                          # dokumentacja
```

## Dokumentacja

| Plik | Temat |
|------|--------|
| [docs/00-zrodla.md](docs/00-zrodla.md) | Źródła z Downloads |
| [docs/01-czym-sa-sieci-neuronowe.md](docs/01-czym-sa-sieci-neuronowe.md) | Czym są sieci neuronowe |
| [docs/02-zasady.md](docs/02-zasady.md) | Pięć podstaw |
| [docs/03-uczenie-i-rozbudowa.md](docs/03-uczenie-i-rozbudowa.md) | Uczenie i rozbudowa |
| [docs/04-wybor-jezyka.md](docs/04-wybor-jezyka.md) | C + C++ + asm + CUDA |
| [docs/05-architektura-modulow.md](docs/05-architektura-modulow.md) | Moduły / pakiety |
| [docs/06-plan-startu.md](docs/06-plan-startu.md) | Plan startu |
| [docs/07-zasady-gof-i-flagi.md](docs/07-zasady-gof-i-flagi.md) | GoF + zero flip-flagów |
| [docs/08-jak-robimy-neuron.md](docs/08-jak-robimy-neuron.md) | Jak robimy neuron |
| [docs/09-pakiet-pl-softai-neuro.md](docs/09-pakiet-pl-softai-neuro.md) | Pakiet `pl.softai.neuro` |
| [docs/10-organizacja-src-i-branche.md](docs/10-organizacja-src-i-branche.md) | **`src/main` / `src/test` + branche** |
| [docs/11-roadmap.md](docs/11-roadmap.md) | Roadmap: layer → MLP → CUDA → … |
| [docs/12-gpu-auto-detect.md](docs/12-gpu-auto-detect.md) | Auto-detekcja GPU (CMake + runtime) |
| [docs/13-engine-abi.md](docs/13-engine-abi.md) | **Facade ABI** dla adapterów zewnętrznych |
| [docs/14-release-v1.md](docs/14-release-v1.md) | Release v1.0 (lekki silnik) |

## Założenia

- Własne neurony i sieci — od zera.
- Bez bibliotek NN / autograd / cuDNN.
- GPU-first: CUDA na RTX 4090 16 GB (LAN).
- Pakiet: **`pl.softai.neuro`** (`src/main|test/pl/softai/neuro/...`).
- GoF, zero flip-flagów.
- **Zmiany w kodzie na osobnych branchach** → merge do `develop` / `master`.

## Build (neuron)

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

## Konsument: `trader-neuro`

Ten silnik jest biblioteką — decyzje, nazwy cech i rynek są **poza nim**. Konsumentem jest
[`trader-neuro`](../trader-neuro), który owija C Facade `pl_softai_neuro_engine_*` adapterem ctypes.

⛔ **Zależność jest jednokierunkowa:** `trader-neuro` → `neuro-network` **tak**;
`neuro-network` → `trader-neuro` albo → `trader-core` **nigdy**. Ten projekt wie tylko o `float[]`,
wagach i MLP — i to jest cecha, nie brak.

**ABI: 1.5.0** (`pl_softai_neuro_engine_abi_version()`); wersję pilnuje test
`src/test/.../engine/test_engine_relu_bce.c`, więc rozjazd z konsumentem jest czerwony, nie cichy.
Kontrakt: [docs/13-engine-abi.md](docs/13-engine-abi.md), wydanie: [docs/14-release-v1.md](docs/14-release-v1.md).

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) na `ubuntu-latest`, na push do `master`/`develop` i na PR:

- `ctest` — `cmake` + `ctest`
- `cppcheck` — `--enable=warning,performance,portability` na `src/`, `--error-exitcode=1`
- `sanitizery` — ta sama bateria pod ASan + UBSan (`detect_leaks=0`; katalog buildu musi nazywać się `build`)

⚠️ `test_dot_neon` jest **pomijany na runnerach nie-ARM** (#3) — NEON nie istnieje na x86, więc jego
„zielone" na CI nie jest dowodem, że ścieżka NEON działa. Dowód daje wyłącznie przebieg na ARM
(lokalnie na Macu).

## Status

Roadmap domknięty na CPU: neuron → layer → **MLP/backprop** → serialize → aktywacje → **CLI** → **NEON** → **GPU stub/CUDA**.  
Szczegóły: [docs/11-roadmap.md](docs/11-roadmap.md).

```bash
# CLI
./build/neuro_cli devices   # auto-detect GPU / backend
./build/neuro_cli train-xor --epochs 3500 --out xor.weights
./build/neuro_cli infer --weights xor.weights --x 0 1
```
