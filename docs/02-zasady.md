# Zasady budowy sieci neuronowych

Według skryptu Pfeifera prawie wszystkie typy ANN to wariacje **czterech (pięciu) podstaw**.

## Pięć podstaw

### 1. Charakterystyka węzła (neuronu)

Trzeba zdefiniować:

- jak sumowane są wejścia,
- jak powstaje poziom aktywacji,
- jak aktualizuje się stan,
- jak stan zamienia się na wyjście.

Standard:

\[
a_i = g\left(\sum_j w_{ij} o_j\right) = g(h_i)
\]

Często \(o_i = a_i\).

**Popularne funkcje aktywacji \(g\):**

| Funkcja | Charakter |
|---------|-----------|
| liniowa | najprostsza matematycznie |
| skokowa (threshold) | jednostka progowa (McCulloch–Pitts / perceptron) |
| sigmoida / logistic | gładki próg, \(g(h)=1/(1+e^{-2\beta h})\) |
| tanh | podobna, zakres ok. \([-1,1]\) |
| Gaussian (RBF) | lokalna odpowiedź |

Wagi dodatnie = pobudzające, ujemne = hamujące.

### 2. Łączność (connectivity)

Który węzeł łączy się z którym i w którą stronę.

- graf skierowany albo **macierz wag** \(W = [w_{ij}]\),
- \(w_{ij}\): połączenie od \(j\) do \(i\) (konwencja z literatury; bywa też odwrotnie),
- macierz wag to w praktyce **„wiedza” sieci**,
- uczenie = zwykle modyfikacja tej macierzy.

Klasyfikacja po łączności:

- **feed-forward** — tylko do przodu (MLP),
- **rekurencyjne** — pętle / połączenia wstecz (Hopfield, dynamika),
- **fully connected** — pełne połączenie warstw / węzłów.

Warstwa = węzły o podobnej roli i podobnych połączeniach (wejściowa, ukryta, wyjściowa).

### 3. Reguła propagacji

Jak aktywacja idzie wzdłuż połączeń do kolejnych neuronów (mnożenie przez wagę, sumowanie, aktywacja).

W MLP typowy przebieg:

1. wektor wejściowy na warstwę wejściową,
2. propagacja do przodu warstwa po warstwie,
3. odczyt wektora wyjściowego.

### 4. Reguła uczenia

Jak zmieniają się siły połączeń w czasie.

Główne rodziny:

| Rodzaj | Idea | Przykłady |
|--------|------|-----------|
| nadzorowane | jest pożądane wyjście \(\zeta\) | perceptron, Adaline/LMS, **backpropagation** |
| nienadzorowane | tylko wzorce wejściowe | competitive / WTA, SOM, ART, Hebb |
| z pamięcią / rekurencją | stany i energia sieci | Hopfield |

Schemat ogólny (skrypt):

\[
\Delta w_{ij} = \eta \cdot f(\text{lokalne informacje})
\]

gdzie \(\eta\) to współczynnik uczenia (*learning rate*).

**Hebb (idea):** „komórki, które razem się aktywują, łączą się mocniej”.

**Perceptron / delta / backprop:** błąd między wyjściem a targetem steruje korektą wag.

### 5. Osadzenie w systemie (embedding)

Jak sieć łączy się ze światem: sensory → sieć → aktuatory / decyzje.

Dla robotów i systemów wbudowanych ta piąta podstawa jest równie ważna jak sam model matematyczny.

---

## Zasady praktyczne przy budowie i rozbudowie

1. **Zaczynaj od najprostszego neuronu i jednej warstwy** — dopiero potem MLP.
2. **Wiedza siedzi w wagach** — rozbudowa funkcji = często nowe wejścia, warstwy, połączenia lub reguły uczenia, nie „if-y” w środku neuronu.
3. **Dane decydują** — bez sensownego zbioru trening/test sieć nie ma czego się nauczyć.
4. **Preprocessing wejścia i kodowanie wyjścia** bywają trudniejsze niż sam backprop.
5. **Generalizacja > dopasowanie treningu** — mierz na zbiorze testowym / walidacji.
6. **Nieliniowość warstw ukrytych** jest potrzebna, gdy problem nie jest liniowo separowalny (klasyczny XOR).
7. **Rozszerzanie architektury** (więcej warstw/neuronów, nowe typy połączeń) rób modularnie: ten sam kontrakt „węzeł + wagi + propagacja + uczenie”.

## Backpropagation — reguła rdzenia MLP

Skrót algorytmu z kursu:

1. Zainicjalizuj wagi małymi liczbami losowymi.
2. Weź wzorzec \(\xi^\mu\) ze zbioru treningowego.
3. Propaguj aktywację do przodu przez wszystkie warstwy.
4. Policz delty na warstwie wyjściowej z błędu \(\zeta - V\).
5. Propaguj błędy **wstecz** przez warstwy ukryte (reguła łańcuchowa).
6. Zaktualizuj wagi: \(\Delta w^{m}_{ij} = \eta\,\delta^{m}_{i}\,V^{m-1}_{j}\).
7. Powtórz dla kolejnych wzorców (online) albo po epoce (offline/batch).

Dla sigmoidy pochodna upraszcza się do \(g'(h) = O(1-O)\) — stąd historyczna popularność tej aktywacji w nauczaniu backpropu.
