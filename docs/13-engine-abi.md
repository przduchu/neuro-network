# Engine ABI — kontrakt dla adapterów zewnętrznych

## Zasada

`pl.softai.neuro.engine` to **Facade** nad MLP: tylko wektory `float`.

- neuro-network **nie zna** tickerów, Bible, Mongo, EV/Kelly.
- Semantyka cech i etykiet żyje w projekcie adaptera (np. `trader-neuro`).
- Kierunek: adapter może zależeć od tego ABI; **neuro-network nigdy nie zależy**
  od `trader-neuro` (ani `trader-core`).

## API (C)

| Funkcja | Rola |
|---------|------|
| `engine_create(sizes, n, seed)` | Factory: sigmoid MLP `[in, h…, out]` |
| `engine_forward(e, x, n, y, m)` | Inferencja |
| `engine_train_sgd(e, x, n, t, m, η)` | Jeden krok SGD |
| `engine_train_sgd_batch(e, X, N, in, T, out, η)` | Batch SGD (row-major) |
| `engine_momentum_state_create` / `destroy` | Factory: bufor prędkości momentum |
| `engine_train_sgd_momentum(e, state, …, η, μ)` | Osobny Command: momentum-SGD |
| `engine_train_sgd_weighted(e, x, n, t, m, η, w)` | Osobny Command: ważony SGD (ABI 1.3) |
| `engine_hidden_dim(e)` | Szerokość ostatniej warstwy ukrytej (ABI 1.3) |
| `engine_forward_embed(e, x, n, out, m)` | Aktywacje ostatniej warstwy ukrytej (ABI 1.3) |
| `engine_save` / `engine_load` | Wagi (format V2) |
| `engine_input_dim` / `engine_output_dim` | Wymiary |

Plain SGD, momentum i weighted to **trzy Commandy** (GoF) — adapter wybiera API, bez flip-flag.

### ABI 1.3 — po co (bez domeny)

- **`train_sgd_weighted`** — jawny kontrakt „ten przykład liczy się z wagą `w`":
  `w=1` ≡ zwykły SGD, `w=0` ≡ no-op (sukces), `w<0` ≡ błąd. Konsument może
  poolować przykłady o niejednorodnej ważności (np. ważenie podobieństwem lub
  świeżością) bez ręcznego skalowania η. Implementacja: Decorator nad Commandem
  SGD — update SGD jest liniowy w η, więc krok z wagą to dokładnie inner Command
  przy η·w (jedna kanoniczna implementacja backprop, zero duplikacji).
- **`forward_embed` / `hidden_dim`** — wyuczona reprezentacja wejścia
  (aktywacje ostatniej warstwy ukrytej) jako wektor osadzeń. Konsument może
  grupować wejścia po podobieństwie zachowania sieci, nie po surowych cechach.
  Sieć `[in, out]` bez warstwy ukrytej: `hidden_dim=0`, `forward_embed` = błąd.

Header: `src/main/pl/softai/neuro/engine/engine.h`  
ABI version: `pl_softai_neuro_engine_abi_version()` → **1.3.0**

## Biblioteka współdzielona

CMake buduje też `libpl_softai_neuro` (SHARED), pod ctypes / FFI:

```text
build/libpl_softai_neuro.dylib   # macOS
build/libpl_softai_neuro.so      # Linux
```

## Przykładowa topologia (bez domeny)

Adapter decyduje o `N`. Rdzeń przyjmuje np.:

```text
sizes = [N, 16, 1]     # challenger A
sizes = [N, 32, 16, 1] # challenger B
```

Wyście `1` + sigmoid → wartość w (0,1). Znaczenie (np. P) nadaje wyłącznie adapter.

## GoF

| Wzorzec | Gdzie |
|---------|--------|
| Facade | `engine.*` |
| Factory Method | `engine_create` → MLP sigmoid; `momentum_state_create` |
| Command / Template Method | `train_sgd` / `train_sgd_momentum` / `train_sgd_weighted` → MLP train |
| Decorator | `mlp_train_sgd_weighted.c` — waga przykładu nad Commandem SGD |
| Adapter (poza tym repo) | [`trader-neuro`](https://github.com/przduchu/trader-neuro) mapuje domenę ↔ float[] |
