#ifndef PL_SOFTAI_NEURO_SERIALIZE_WEIGHTS_H
#define PL_SOFTAI_NEURO_SERIALIZE_WEIGHTS_H

#include <pl/softai/neuro/mlp/mlp.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Simple portable text format for MLP weights (own format, no external libs).
 * Magic line: PLSOFTAI_NEURO_MLP_V1
 */
int pl_softai_neuro_mlp_save_weights(
    const pl_softai_neuro_mlp *mlp,
    const char *path);

pl_softai_neuro_mlp *pl_softai_neuro_mlp_load_weights(const char *path);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_SERIALIZE_WEIGHTS_H */
