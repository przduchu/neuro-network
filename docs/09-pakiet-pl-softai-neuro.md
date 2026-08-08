# Organizacja pakietu: `pl.softai.neuro`

## Konwencja SoftAI

We wszystkich projektach SoftAI stosowany jest pakiet bazowy **`pl.softai`**.  
Ten projekt używa:

```text
pl.softai.neuro
```

Dotyczy to układu katalogów, przestrzeni nazw C++, prefiksów symboli C oraz przyszłych bindingów (Python/Java), żeby nazewnictwo było spójne z resztą ekosystemu SoftAI.

Layout źródeł: [10-organizacja-src-i-branche.md](10-organizacja-src-i-branche.md).

---

## Mapowanie na języki

| Środowisko | Forma |
|------------|--------|
| Pakiet (logiczny) | `pl.softai.neuro` |
| Katalogi w `src/main` i `src/test` | `pl/softai/neuro/...` |
| C++ / CUDA (host/device C++) | `namespace pl::softai::neuro { ... }` |
| Czyste C (publiczne ABI) | prefiks `pl_softai_neuro_` |
| Asm (symbole eksportowane) | ten sam prefiks C ABI, `extern "C"` |
| Python (gdy kiedyś binding) | `pl.softai.neuro` |
| Java (gdy kiedyś binding) | `pl.softai.neuro` |

### Segment domenowy: `neuron`

```text
pl.softai.neuro.neuron
```

| Podpakiet | Rola | Gdzie w tree |
|-----------|------|----------------|
| `pl.softai.neuro.common` | typy, błędy, layout | `src/main/pl/softai/neuro/common/` |
| `pl.softai.neuro.neuron` | sztuczny neuron, aktywacje, uczenie | `src/main/pl/softai/neuro/neuron/` |
| `pl.softai.neuro.layer` | warstwa N neuronów (Composite) | `src/main/pl/softai/neuro/layer/` |
| `pl.softai.neuro.mlp` | MLP + własny backprop | `src/main/pl/softai/neuro/mlp/` |
| `pl.softai.neuro.serialize` | zapis/odczyt wag | `src/main/pl/softai/neuro/serialize/` |
| `pl.softai.neuro.host` | CLI C++ | `src/main/pl/softai/neuro/host/` |
| `pl.softai.neuro.cpu` | dot scalar / NEON | `src/main/pl/softai/neuro/cpu/` |
| `pl.softai.neuro.gpu` | CUDA dense forward (Strategy) lub none | `src/main/pl/softai/neuro/gpu/` |

Testy: te same pakiety pod `src/test/pl/softai/neuro/...`.

---

## Układ katalogów w repo

```text
neuro-network/
  docs/
  src/
    main/
      pl/softai/neuro/neuron/
        neuron.h
        activation.h
        learn.h
        neuron.c
        neuron_factory.c
        activation_step.c
        activation_sigmoid.c
        learn.c
        learn_perceptron.c
        learn_delta.c
    test/
      pl/softai/neuro/neuron/
        test_neuron_forward.c
        test_neuron_learn.c
  CMakeLists.txt
```

Include:

```c
#include <pl/softai/neuro/neuron/neuron.h>
```

(z `-I src/main`)

---

## Prefiks C ABI (neuron)

```c
pl_softai_neuro_neuron *pl_softai_neuro_neuron_create_step(...);
float pl_softai_neuro_neuron_forward(...);
int pl_softai_neuro_neuron_learn_perceptron(...);
```

## Zasady

1. Kod produkcyjny tylko w `src/main/pl/softai/neuro/...`
2. Testy tylko w `src/test/pl/softai/neuro/...`
3. Publiczne symbole C: `pl_softai_neuro_...`
4. GoF / zero flip-flagów: [07-zasady-gof-i-flagi.md](07-zasady-gof-i-flagi.md)
5. Zmiany w kodzie na osobnych branchach: [10-organizacja-src-i-branche.md](10-organizacja-src-i-branche.md)
