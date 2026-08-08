# Roadmap `neuro-network`

Kolejność prac (ustalona):

| # | Zakres | Pakiet / miejsce | Status |
|---|--------|------------------|--------|
| 1 | Pojedynczy neuron: forward | `pl.softai.neuro.neuron` | done |
| 2 | Uczenie neuronu (perceptron / delta) | `pl.softai.neuro.neuron` | done |
| 3 | Testy uczenia | `src/test/pl/softai/neuro/neuron` | done |
| 4 | **Warstwa N neuronów (Composite)** — wspólne wejście, tablica neuronów, forward warstwy | `pl.softai.neuro.layer` | in progress |
| 5 | MLP 2–3 warstwy + własny backprop | `pl.softai.neuro` (+ host) | todo |
| 6 | CUDA na RTX 4090 — ten sam kontrakt na GPU | `pl.softai.neuro.gpu` | todo |
| 7 | Asm/SIMD dopiero po profilowaniu | `pl.softai.neuro.cpu` | todo |
| 8 | Serializacja wag, więcej aktywacji, CLI host w C++ | neuron / host | todo |

Zasady bez zmian: GoF, zero flip-flagów, `src/main` / `src/test`, osobne branche na zmiany w kodzie.
