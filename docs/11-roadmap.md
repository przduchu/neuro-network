# Roadmap `neuro-network`

| # | Zakres | Pakiet | Status |
|---|--------|--------|--------|
| 1 | Pojedynczy neuron: forward | `pl.softai.neuro.neuron` | done |
| 2 | Uczenie neuronu (perceptron / delta) | `pl.softai.neuro.neuron` | done |
| 3 | Testy uczenia | `src/test/.../neuron` | done |
| 4 | Warstwa N neuronów (Composite) | `pl.softai.neuro.layer` | done |
| 5 | MLP 2–3 warstwy + własny backprop | `pl.softai.neuro.mlp` | done |
| 6 | CUDA + auto-detect GPU | `pl.softai.neuro.gpu` | done — [12-gpu-auto-detect.md](12-gpu-auto-detect.md) |
| 7 | Asm/SIMD po profilowaniu | `pl.softai.neuro.cpu` | done (NEON + profil w teście) |
| 8 | Serializacja wag, więcej aktywacji, CLI host C++ | serialize / neuron / host | done |

Zasady: GoF, zero flip-flagów, `src/main` / `src/test`, osobne branche.

## Testy (pakiety)

| Suite | Path |
|-------|------|
| activations | `src/test/pl/softai/neuro/neuron/test_neuron_activations.c` |
| mlp xor | `src/test/pl/softai/neuro/mlp/test_mlp_xor.c` |
| weights | `src/test/pl/softai/neuro/serialize/test_weights_roundtrip.c` |
| cpu/neon | `src/test/pl/softai/neuro/cpu/test_dot_neon.c` |
| layer compute | `test_layer_compute_factory.c` |
| mlp train | `test_mlp_train_command.c` |
| gpu | `test_gpu_backend.c`, `test_gpu_strategy_factory.c` |
| cli | `test_cli_commands.cpp`, `test_cli_train_xor.sh` |

Na laptopie z RTX 4090: CMake wykryje `nvcc`, zbuduje `gpu_strategy_cuda.cu` zamiast `gpu_strategy_cuda_absent.c` (`sm_89`).
