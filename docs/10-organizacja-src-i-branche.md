# Organizacja `src/` i workflow branchy

## Układ katalogów (jak w SoftAI / Maven-style)

```text
neuro-network/
  src/
    main/                      # kod produkcyjny
      pl/softai/neuro/...      # pakiety SoftAI
    test/                      # testy
      pl/softai/neuro/...      # te same pakiety co w main
  docs/
  CMakeLists.txt
```

- **`src/main`** — źródła klas / modułów projektu (`.c`, `.h`, później `.cpp`, `.cu`, …) pod `pl/softai/neuro/...`
- **`src/test`** — źródła testów pod analogicznymi pakietami `pl/softai/neuro/...`
- Include path produkcyjny: `-I src/main` → `#include <pl/softai/neuro/neuron/neuron.h>`
- Include path testów: `-I src/test` → np. `#include <pl/softai/neuro/support/test_assert.h>`

Przykład testów uczenia neuronu:

```text
src/test/pl/softai/neuro/neuron/
  test_neuron_learn_perceptron.c
  test_neuron_learn_delta.c
  test_neuron_learn_command.c
src/test/pl/softai/neuro/support/
  test_assert.h
```

Nie trzymamy już kodu pod `modules/core_c/include` ani `modules/core_c/src`.

## Workflow Git (od tej chwili)

| Branch | Rola |
|--------|------|
| `master` / `main` | stabilna linia; zmiany przez merge |
| `develop` | linia integracyjna; merge z branchy roboczych |
| `feature/*`, `chore/*`, `fix/*` | **oddzielne branche** do zmian w kodzie |

Zasady:

1. Nową pracę w kodzie zaczynamy od **osobnego brancha** (nie commit bezpośrednio na `master`/`develop`).
2. Po review / akceptacji: merge do `develop`, potem do `master`/`main` (albo FF, jeśli tak ustalimy w danym PR).
3. Docs-only hotfixy mogą iść jak dotąd, ale preferowany jest też krótki branch.

## Status

Layout `src/main` + `src/test` obowiązuje; dalsze zmiany kodu tylko na osobnych branchach.
