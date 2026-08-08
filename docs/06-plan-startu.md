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
| 1 | 1 neuron, tylko **forward** | `core_c` | wejścia → wagi → \(h=\sum w_i x_i + b\) → aktywacja → wyjście |
| 2 | reguła uczenia (perceptron / delta) | `core_c` | pojedynczy neuron „uczy się” |
| 3 | warstwa N neuronów | `core_c` (+ host) | łączność, wspólne wejście |
| 4 | 2–3 warstwy + własny backprop | `core_c` / `host_cxx` | sieć nadzorowana od zera |
| 5 | ten sam kontrakt na CUDA | `gpu_cuda` | obliczenia na RTX 4090 |
| 6 | opcjonalny asm / SIMD | `cpu_kernels` | optymalizacja po profilowaniu |

## Etap 0 — minimalny neuron (teraz)

**Język:** czyste C (CPU).

**Zakres:**

1. Struct / bufor wag + bias.
2. Funkcja aktywacji na start: próg (McCulloch–Pitts) **albo** sigmoida (wybór przy implementacji; można obie).
3. `forward`: liczy \(h\) i wyjście.
4. Prosty test / przykład z ręcznie zadanymi wagami (bez frameworków).

**Poza zakresem etapu 0:** CUDA, asm, wielowarstwowość, cuBLAS, jakiekolwiek gotowe libki NN.

## Kontrakt (roboczy, do doprecyzowania w kodzie)

Kierunek API (C ABI), nazwy robocze:

- inicjalizacja neuronu (liczba wejść, wagi, bias, rodzaj aktywacji),
- `nn_neuron_forward(neuron, inputs, n) → output`,
- zwolnienie zasobów,
- (w kroku 2) aktualizacja wag wg reguły uczenia.

Szczegóły sygnatur ustalamy przy pierwszym kodzie w `modules/core_c/`.

## Status

Ustalenia zaakceptowane. Następna praca implementacyjna = **krok 1**: pojedynczy neuron forward w C.
