# Zasady projektowe: GoF i brak flip-flagów

## Twarde reguły

1. **Żadnych flip-flagów** — nie sterujemy zachowaniem przez przełączniki typu:
   - `if (use_cuda)`, `if (flag)`, `bool enable_x`,
   - `switch (mode)` / enum „wybierz algorytm w runtime przez flagę”,
   - `#ifdef FEATURE_X` jako sposób na warianty logiki biznesowej,
   - „magiczne” inty/`options` bitfield zamiast osobnych typów i strategii.

2. **Wszystko w ramach wzorców GoF** (Gang of Four) — architektura i rozszerzenia przez wzorce, nie przez flagi.

3. **Czyste C i asm** nie mają klas OOP, więc stosujemy **analogiczną organizację do GoF** (te same role, inne środki językowe).

Te reguły obowiązują od pierwszego neuronu i wszystkich kolejnych modułów (`core_c`, `host_cxx`, `cpu_kernels`, `gpu_cuda`, …).

---

## Co zamiast flip-flagów

| Zamiast… | Robimy… (GoF / analog) |
|----------|-------------------------|
| `if (activation == SIGMOID)` | **Strategy** — osobna funkcja/obiekt aktywacji |
| `if (use_gpu)` w środku neuronu | **Bridge / Strategy** — osobna implementacja backendu (CPU vs CUDA), wybór na składaniu obiektu/grafu, nie w `forward` |
| `bool train_mode` rozrzucony po kodzie | osobne ścieżki / **State** albo osobne operacje `forward` vs `train_step` |
| `#ifdef DEBUG_MATH` w logice neuronu | osobny dekorator / osobny build target testowy, nie flaga w rdzeniu |
| rosnący `switch (neuron_kind)` | **Factory Method** + osobne typy / vtable |

Nowe zachowanie = **nowy typ / nowa strategia / nowy moduł**, nie nowy bit w fladze.

---

## GoF a C / asm (mapowanie)

| Wzorzec GoF | C++ | Czyste C (analog) | Asm (analog) |
|-------------|-----|-------------------|--------------|
| **Strategy** | interfejs + klasy | `typedef` funkcji + wskaźniki w struct | osobne symbole procedur, wybór adresu przy init |
| **Factory Method** | factory class / function | `nn_*_create_*(...)` zwracające gotowy obiekt | nie tworzymy obiektów w asm — factory zostaje w C/C++ |
| **Abstract Factory** | rodzina fabryk | zestaw `create_*` dla rodziny (CPU ref / CUDA) | — |
| **Bridge** | abstrakcja ⟂ implementacja | struct API + osobny plik implementacji (`.c` / `.cu`) | kernel asm wołany z ustalonego ABI |
| **Composite** | drzewo warstw | struct warstwy z tablicą neuronów / dzieci | — |
| **Decorator** | owijanie zachowania | struct opakowujący + te same function pointers | — |
| **Template Method** | szkielet algorytmu | funkcja szkieletu wołająca haki (wskaźniki) | — |
| **Singleton** | ostrożnie, raczej unikamy globali | **preferujemy brak** — jawne przekazywanie kontekstu | brak globalnego stanu ukrytego |
| **Observer** | eventy treningu | callbacki C (`on_epoch`) | — |
| **Command** | krok treningu jako obiekt | struct komendy + `execute` fn ptr | — |

Asm jest **liściem obliczeniowym** (procedury), nie miejscem na flip-flagi ani na rozrastającą się politykę — polityka zostaje w C/C++ przez Strategy/Factory.

---

## Zastosowanie do pierwszego neuronu

Neuron **nie** dostaje `enum activation_type` obsługiwanego `switch`em w `forward`.

Zamiast tego (**Strategy**):

```text
NnActivation {
    apply(h) -> y
    // opcjonalnie później: derivative(y) -> g'   (osobna strategia / ten sam obiekt)
}

NnNeuron {
    weights[], bias
    activation: NnActivation   // wstrzyknięte przy create
}

forward(neuron, x):
    h = dot(w, x) + b
    y = neuron.activation.apply(h)
```

W C:

- `typedef float (*nn_activation_fn)(float h, void *ctx);`
- osobne funkcje `nn_act_step`, `nn_act_sigmoid`, …
- factory: `nn_neuron_create_with_activation(...)` albo `nn_neuron_create_step(...)` / `nn_neuron_create_sigmoid(...)`  
  — **osobne fabryki**, nie jedna z flagą.

Backend CPU vs CUDA (**Bridge**): ten sam kontrakt neuronu/warstwy, osobne implementacje w `cpu_kernels` / `gpu_cuda`, wybór przy składaniu systemu (factory), nie `if (gpu)` w środku `forward`.

---

## Checklist przeglądu kodu

PR / commit jest OK tylko jeśli:

- [ ] brak nowych flip-flagów sterujących algorytmem,
- [ ] wariant zachowania ma nazwany wzorzec GoF (lub jawny analog C),
- [ ] rozszerzenie da się dodać bez edycji `switch`/`if` w istniejącym rdzeniu (Open/Closed przez Strategy/Factory),
- [ ] asm/CUDA nie wprowadza własnych flag trybu — tylko ustalone ABI.

## Status

Zasada obowiązuje w całym projekcie `neuro-network` od tej chwili.
