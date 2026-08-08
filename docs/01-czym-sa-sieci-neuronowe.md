# Na czym polegają sieci neuronowe

## Idea

Sztuczna sieć neuronowa (ANN) to system złożony z **wielu prostych elementów obliczeniowych** (neuronów / węzłów), które:

- działają idealnie **równolegle** i asynchronicznie,
- łączą się połączeniami o **wagach** (odpowiednik synaps),
- przez **uczenie** nabywają, przechowują i wykorzystują wiedzę z doświadczenia.

Matematycznie sieć jest „maszyną mapującą”: modeluje funkcję z wejścia na wyjście.

Źródła: skrypt Pfeifera oraz USM (Skubalska-Rafajłowicz).

## Od biologii do modelu

Z neuronu biologicznego bierze się uproszczoną metaforę:

| Biologia | Model sztuczny |
|----------|----------------|
| dendryty / synapsy | wejścia + wagi |
| ciało komórki (soma) | sumowanie sygnałów + funkcja aktywacji |
| akson | wyjście przekazywane do kolejnych neuronów |

To **mocne uproszczenie** — związek z biologią jest metaforyczny, ale nawet taki model potrafi robić użyteczne obliczenia (klasyfikacja, aproksymacja, sterowanie).

## Co daje „styl mózgowy” obliczeń

Względem klasycznego komputera sekwencyjnego materiały podkreślają:

1. **Równoległość i gęste połączenia** — wiele prostych jednostek naraz.
2. **Graceful degradation** — szum, uszkodzenia części systemu nie muszą zatrzymać działania.
3. **Generalizacja** — podobne wejścia → podobne wyjścia (kluczowe w świecie rzeczywistym).
4. **Uczenie / adaptacja** — parametry (głównie wagi) zmieniają się w czasie.
5. **Pamięć asocjacyjna** — dostęp po treści, nie po adresie (np. sieci Hopfielda).
6. **Nieliniowość** — neuron ma nieliniową charakterystykę wejście→wyjście.

Pojedynczy neuron nie jest „inteligentny”; inteligentne zachowanie **emerguje** z interakcji wielu jednostek (i często z osadzenia w środowisku / ciele — *embodiment*).

## Klasyczny model neuronu

Wejścia \(x_1,\ldots,x_n\) i wagi \(w_1,\ldots,w_n\):

\[
h = \sum_j w_j x_j \quad (+ \text{bias})
\]

\[
a = g(h)
\]

gdzie \(g\) to funkcja aktywacji (progowa McCullocha–Pittsa, liniowa, sigmoida, tanh, …).

**Net input** \(h\) to ważona suma; wyjście to nieliniowa transformacja tej sumy.

## Typowe architektury (z materiałów)

1. **Perceptron / Adaline** — prosta klasyfikacja liniowa / LMS.
2. **MLP (multi-layer perceptron)** — warstwy ukryte + uczenie **backpropagation**.
3. **Sieci rekurencyjne** — pętle, pamięć; m.in. **Hopfield** (pamięć asocjacyjna).
4. **Sieci nienadzorowane** — competitive learning, ART, mapy Kohonena (SOM), uczenie Hebba.

## Kiedy sieć ma sens

Procedura modelowania z kursu Pfeifera (skrót):

1. Problem da się ująć jako klasyfikację / mapowanie.
2. Potrzebna jest **generalizacja** (podobne wejścia → podobne wyjścia).
3. Mapowanie wejście→wyjście jest **nieznane** lub trudne do zapisania wzorem (albo zależy nam na odporności).
4. Jest dużo **dobrych danych** treningowych i testowych.
5. Da się sensownie zakodować wejście i wyjście (preprocessing!).
6. Dobieramy architekturę, miary jakości, walidację.

Sieci **nie są** domyślnym wyborem do czystej logiki, symboliki czy dobrze znanego wzoru — tam klasyczne metody zwykle wygrywają.
