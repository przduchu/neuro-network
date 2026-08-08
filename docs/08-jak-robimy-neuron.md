# Jak robimy neuron — architektura i kod

Dokument opisuje **jak budujemy pierwszy (i kolejne) neurony** w `neuro-network`: model z literatury, układ w kodzie, wzorce GoF, zakres plików.  
Zasady ogólne: [07-zasady-gof-i-flagi.md](07-zasady-gof-i-flagi.md). Plan kroków: [06-plan-startu.md](06-plan-startu.md).

## Model z literatury (co implementujemy)

Zgodnie z Pfeifer / USM / McCulloch–Pitts:

```text
x1 ──► w1 ──┐
x2 ──► w2 ──┤
…           ├──► h = Σ (wi · xi) + b  ──►  y = g(h)
xn ──► wn ──┘
            bias b
```

| Symbol | W kodzie | Opis |
|--------|----------|------|
| \(x_i\) | tablica `const float *inputs` | wejścia |
| \(w_i\) | `float *weights` w neuronie | wagi (synapsy) |
| \(b\) | `float bias` | próg / bias |
| \(h\) | lokalna zmienna w `forward` | net input |
| \(g\) | **Strategy** aktywacji | funkcja aktywacji |
| \(y\) | zwracane `float` | wyjście neuronu |

Na etapie 0: tylko **forward**. Uczenie (zmiana wag) = osobny krok później, nie flaga w `forward`.

---

## Wzorce GoF w neuronie

| Wzorzec | Rola |
|---------|------|
| **Strategy** | aktywacja (`step`, `sigmoid`, później inne) — osobne funkcje, wstrzyknięte do neuronu |
| **Factory Method** | `nn_neuron_create_step`, `nn_neuron_create_sigmoid`, … — składają neuron z właściwą strategią |
| **(później) Bridge** | ten sam kontrakt neuronu vs implementacja CPU / CUDA — bez `if (gpu)` w `forward` |
| **(później) Command** | krok uczenia jako osobna operacja, nie tryb treningowy we `forward` |

**Zakaz:** `enum activation` + `switch` w `forward`, `bool training`, flip-flagi backendu.

---

## Organizacja w czystym C (analog GoF)

Pakiet: **`pl.softai.neuro.neuron`** (zamiast ogólnego `entity`) — [09-pakiet-pl-softai-neuro.md](09-pakiet-pl-softai-neuro.md).

### Typy (szkic API)

```c
/* Strategy: aktywacja */
typedef float (*pl_softai_neuro_activation_fn)(float h, void *ctx);

typedef struct pl_softai_neuro_activation {
    pl_softai_neuro_activation_fn apply;
    void *ctx;              /* opcjonalny kontekst strategii; może być NULL */
} pl_softai_neuro_activation;

/* Neuron */
typedef struct pl_softai_neuro_neuron {
    size_t input_count;
    float *weights;         /* długość input_count */
    float bias;
    pl_softai_neuro_activation activation;
} pl_softai_neuro_neuron;
```

### Operacje

```c
/* Factory Method — osobne fabryki, nie jedna z flagą */
pl_softai_neuro_neuron *
pl_softai_neuro_neuron_create_step(size_t n, const float *weights, float bias);

pl_softai_neuro_neuron *
pl_softai_neuro_neuron_create_sigmoid(size_t n, const float *weights, float bias);

/* ewentualnie: create z wstrzykniętą strategią (nadal bez flip-flag) */
pl_softai_neuro_neuron *
pl_softai_neuro_neuron_create(size_t n, const float *weights, float bias,
                              pl_softai_neuro_activation activation);

void pl_softai_neuro_neuron_destroy(pl_softai_neuro_neuron *neuron);

/* Forward — zawsze ta sama ścieżka */
float pl_softai_neuro_neuron_forward(const pl_softai_neuro_neuron *neuron,
                                     const float *inputs,
                                     size_t input_count);
```

### Algorytm `forward` (pseudokod)

```text
assert input_count == neuron.input_count
h ← 0
for i in 0 .. n-1:
    h ← h + neuron.weights[i] * inputs[i]
h ← h + neuron.bias
y ← neuron.activation.apply(h, neuron.activation.ctx)
return y
```

### Strategie aktywacji (osobne jednostki)

| Strategia | Wzór / zachowanie | Plik (propozycja) |
|-----------|-------------------|-------------------|
| step (McCulloch–Pitts) | \(y = 1\) gdy \(h \ge 0\), inaczej \(0\) | `activation_step.c` |
| sigmoid | \(y = 1 / (1 + e^{-h})\) | `activation_sigmoid.c` |

Nowa aktywacja = **nowy plik + nowa fabryka**, bez edycji ciała `pl_softai_neuro_neuron_forward`.

---

## Co będzie w repozytorium (etap 0)

Układ plików (zaimplementowany):

```text
modules/
  core_c/
    include/pl/softai/neuro/neuron/
      neuron.h
      activation.h
    src/pl/softai/neuro/neuron/
      neuron.c
      neuron_factory.c
      activation_step.c
      activation_sigmoid.c
    tests/
      test_neuron_forward.c
```

Build: CMake, library `pl_softai_neuro_neuron` + test `test_neuron_forward`.  
**Bez** CUDA, asm, zewnętrznych libek NN.

### Co robi test referencyjny

1. Utwórz neuron step z znanymi wagami (np. \(w=(1,1)\), \(b=-1.5\)).
2. Podaj wektory wejść (np. XOR-like / proste przypadki liniowe).
3. Sprawdź wyjście względem ręcznie policzonego \(g(h)\).
4. To samo dla sigmoidy na 1–2 wektorach (tolerancja float).

---

## Czego nie robimy w kodzie neuronu (etap 0)

- GPU / CUDA / kopiowanie H↔D  
- assembler / SIMD  
- warstw, batchy, backprop  
- `if (training)`, enumów trybu, feature flagów  
- cuDNN, cuBLAS, PyTorch, jakichkolwiek gotowych warstw  

---

## Rozszerzenia później (bez łamania kontraktu)

| Potrzeba | Jak (GoF) |
|----------|-----------|
| uczenie perceptron / delta | osobna funkcja lub **Command** `nn_neuron_learn_*` |
| pochodna aktywacji do backprop | metoda/strategia `derivative` w tym samym obiekcie aktywacji albo osobna Strategy |
| wiele neuronów | **Composite** — warstwa jako kolekcja neuronów |
| CUDA | **Bridge** / Abstract Factory: ta sama semantyka forward, inna implementacja w `gpu_cuda` |

---

## Uczenie (krok 2) — zaimplementowane

- API: `learn.h` — **Command** `pl_softai_neuro_neuron_learn` + **Strategy** reguł.
- Reguły: `learn_perceptron` (update tylko przy błędzie), `learn_delta` (zawsze Δ od błędu wyjścia).
- `forward` bez trybu treningowego; wagi zmienia tylko `adjust` wołane z reguły.
- Test: `test_neuron_learn.c` — perceptron uczy AND; delta przesuwa sigmoidę w stronę targetu.

## Status

Kroki 1–2 **zaimplementowane** w `pl.softai.neuro.neuron`.  
Następny krok: warstwa N neuronów (Composite).
