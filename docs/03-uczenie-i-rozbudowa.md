# Uczenie sieci i rozbudowa funkcjonalności

## Trzy tryby uczenia (z materiałów)

### Nadzorowane (supervised)

Zbiór par: wejście → pożądane wyjście.

- **Perceptron** — korekta wag przy złej klasyfikacji (problemy liniowo separowalne).
- **Adaline / LMS** — minimalizacja błędu kwadratowego.
- **MLP + backpropagation** — uczenie nieliniowych mapowań przez gradient błędu.

### Nienadzorowane (unsupervised)

Tylko wzorce wejściowe — sieć sama odkrywa strukturę (klastry, mapy cech).

- competitive learning / winner-take-all,
- ART (Adaptive Resonance Theory),
- mapy Kohonena (SOM),
- uczenie Hebba (bez konkurencji).

### Pamięć asocjacyjna / rekurencja

Sieci ze stanem i dynamiką (np. Hopfield) — odtwarzanie wzorca z fragmentu / szumu.

---

## Minimalny cykl życia w projekcie `neuro-network`

Implementacja nisko poziomowa (C / ewentualnie asm) — **własne** typy i pętle, bez bibliotek NN.

```text
dane → kodowanie wejścia → sieć (forward) → wyjście
                ↑                    ↓
           reguła uczenia  ←  błąd / sygnał lokalny
```

Kroki implementacyjne:

1. **Neuron** — własne wagi, bias, aktywacja, `forward` (struct + funkcje).
2. **Warstwa / sieć** — własne tablice/macierze wag + propagacja w pętlach `for`.
3. **Funkcja straty** — np. błąd kwadratowy napisany ręcznie.
4. **Trening** — pętla epok: forward → błąd → update wag (własny backprop).
5. **Ewaluacja** — osobny zbiór testowy, metryki.
6. **Serializacja** — zapis/odczyt wag do własnego formatu pliku.

## Jak rozbudowywać (kolejne funkcje)

Rozszerzenia naturalnie wynikają z „pięciu podstaw”:

| Chcesz dodać… | Co zmieniasz |
|---------------|--------------|
| nową aktywację (ReLU, tanh, softmax) | charakterystyka węzła |
| bias, dropout, normalizację | węzeł / warstwa |
| kolejną warstwę ukrytą | łączność + propagacja |
| połączenia wstecz / RNN | łączność (rekurencja) |
| inny optimizer (momentum, Adam) | reguła uczenia |
| uczenie bez etykiet | reguła uczenia + brak targetu |
| wejścia z czujników / API | embedding (I/O świata) |
| wizualizację wag / loss | narzędzia wokół treningu |

Zasada projektowa: **rdzeń (neuron, macierz wag, forward, update) zostaje stabilny**; nowe funkcje dokładamy jako wtyczki do jednej z pięciu podstaw, a nie jako osobną „magię”.

## Pułapki z literatury (warte unikania)

- XOR / parity źle uczą intuicji generalizacji — podobne wejścia dają skrajnie różne wyjścia.
- Zbyt mało danych lub brak zbioru testowego → złudzenie, że „sieć działa”.
- Zła reprezentacja wejścia/wyjścia psuje nawet poprawny backprop.
- Ręcznie ustawiane wagi przy większej sieci są praktycznie nierealne — **uczenie jest konieczne**.
