# Plan startu implementacji

## Ustalenie

Zaczynamy od **pojedynczego neuronu**, nie od całej sieci i nie od GPU.

Tak zaczynają też materiały źródłowe projektu (Pfeifer, USM, DHS): najpierw charakterystyka węzła / model sztucznego neuronu, potem łączność, uczenie, warstwy, dopiero potem skomplikowane architektury.

## Dlaczego nie od CUDA / całej sieci

- Potrzebujemy **referencji liczbowej** na CPU: wiadomo, że \(h\), aktywacja i wyjście są poprawne.
- GPU (RTX 4090) dokładamy, gdy kontrakt neuronu / warstwy jest stabilny — ten sam forward przenosimy do własnych kerneli CUDA.
- Assembler tylko później, na zmierzonych hotspotach.

## Drabinka kroków

| Krok | Zakres | Moduł (docelowo) | Cel |
|------|--------|------------------|-----|
| 1 | 1 neuron, tylko **forward** | `pl.softai.neuro.neuron` | wejścia → wagi → \(h=\sum w_i x_i + b\) → aktywacja → wyjście |
| 2 | reguła uczenia (perceptron / delta) | `pl.softai.neuro.neuron` | pojedynczy neuron „uczy się” |
| 3 | warstwa N neuronów | `pl.softai.neuro` (+ host) | łączność, wspólne wejście |
| 4 | 2–3 warstwy + własny backprop | neuron + host | sieć nadzorowana od zera |
| 5 | ten sam kontrakt na CUDA | `gpu_cuda` | obliczenia na RTX 4090 |
| 6 | opcjonalny asm / SIMD | `cpu_kernels` | optymalizacja po profilowaniu |

## Etap 0 — minimalny neuron (teraz)

Pełny opis architektury, API i plików: **[08-jak-robimy-neuron.md](08-jak-robimy-neuron.md)**.  
Zasady GoF / zero flag: [07-zasady-gof-i-flagi.md](07-zasady-gof-i-flagi.md).

**Skrót:** czyste C, CPU, Strategy (aktywacja) + Factory Method, tylko `forward`, test referencyjny.

## Status

Kroki 1–4: neuron, uczenie, testy uczenia, **warstwa Composite** (`pl.softai.neuro.layer`).  
Pełny backlog: [11-roadmap.md](11-roadmap.md).  
Następny: MLP + własny backprop.
