# Release v1.0 — lekki silnik (domain-free)

## Zakres

- Facade `pl.softai.neuro.engine` ABI **1.0.0**
- Shared library `libpl_softai_neuro` (ctypes / FFI)
- Topologia traktowana wyłącznie jako tablica `sizes[]` (np. 18→16→1 po stronie adaptera)

## Poza zakresem v1

- Semantyka tickera / Mongo / Redis (→ `trader-neuro`)
- Duże sieci / embeddingi

## Testy

- `test_engine_abi`
- `test_engine_light_topology` (kształt 18→16→1 bez domeny)
- `test_engine_deep_topology` (kształt 18→32→16→1 bez domeny) — ABI 1.2+
- `test_engine_momentum` (Command momentum-SGD) — ABI 1.2+
