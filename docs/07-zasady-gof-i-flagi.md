# Zasady projektowe: GoF i brak flip-flagów

## Twarde reguły

1. **Żadnych flip-flagów** — nie sterujemy zachowaniem przez przełączniki typu:
   - `if (use_cuda)`, `if (flag)`, `bool enable_x`,
   - `switch (mode)` / enum „wybierz algorytm w runtime przez flagę”,
   - `#ifdef FEATURE_X` jako sposób na warianty logiki biznesowej,
   - „magiczne” inty/`options` bitfield zamiast osobnych typów i strategii.

2. **Wszystko w ramach wzorców GoF** (Gang of Four) — architektura i rozszerzenia przez wzorce, nie przez flagi.

3. **Czyste C i asm** nie mają klas OOP, więc stosujemy **analogiczną organizację do GoF** (te same role, inne środki językowe).

Te reguły obowiązują **zawsze** — od pierwszego neuronu po MLP, GPU auto-detect, CLI i kolejne pakiety `pl.softai.neuro.*` (`neuron`, `layer`, `mlp`, `cpu`, `gpu`, `host`, `serialize`, …).

Przy każdej nowej zmianie w kodzie: nazwij zastosowany wzorzec GoF (lub analog C/asm) w API / strukturze plików; nie dodawaj flip-flagów.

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
Pełny opis budowy, API i plików: **[08-jak-robimy-neuron.md](08-jak-robimy-neuron.md)**.

Skrót: **Strategy** (aktywacja) + **Factory Method** (create_step / create_sigmoid); później **Bridge** CPU/CUDA — bez `if (gpu)` w `forward`.

---

## Checklist przeglądu kodu

PR / commit jest OK tylko jeśli:

- [ ] brak nowych flip-flagów sterujących algorytmem,
- [ ] wariant zachowania ma nazwany wzorzec GoF (lub jawny analog C),
- [ ] rozszerzenie da się dodać bez edycji `switch`/`if` w istniejącym rdzeniu (Open/Closed przez Strategy/Factory),
- [ ] asm/CUDA nie wprowadza własnych flag trybu — tylko ustalone ABI.

## Status

Zasada obowiązuje w całym projekcie `neuro-network` od tej chwili.

Ta sama konwencja obowiązuje w adapterze **trader-neuro**
(`pl.softai.trader.neuro` — zob. `trader-neuro/docs/03-zasady-gof-i-flagi.md`):
zero flip-flagów, tylko ewolucja przez GoF.
