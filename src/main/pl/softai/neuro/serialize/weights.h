#ifndef PL_SOFTAI_NEURO_SERIALIZE_WEIGHTS_H
#define PL_SOFTAI_NEURO_SERIALIZE_WEIGHTS_H

#include <pl/softai/neuro/mlp/mlp.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Text weight format (own format, no external libs).
 * Save writes V2 (sizes + Activation Strategy ids + weights).
 * Load accepts V2 and legacy V1 (V1 ⇒ sigmoid Factory).
 */
int pl_softai_neuro_mlp_save_weights(
    const pl_softai_neuro_mlp *mlp,
    const char *path);

pl_softai_neuro_mlp *pl_softai_neuro_mlp_load_weights(const char *path);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_SERIALIZE_WEIGHTS_H */
