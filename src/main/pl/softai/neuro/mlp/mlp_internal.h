#ifndef PL_SOFTAI_NEURO_MLP_MLP_INTERNAL_H
#define PL_SOFTAI_NEURO_MLP_MLP_INTERNAL_H

#include <pl/softai/neuro/mlp/mlp.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Internal accessors for train Template Method (not public ABI). */
float **pl_softai_neuro_mlp_activations(pl_softai_neuro_mlp *mlp);
size_t *pl_softai_neuro_mlp_activation_sizes(pl_softai_neuro_mlp *mlp);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_MLP_MLP_INTERNAL_H */
