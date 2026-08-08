#ifndef PL_SOFTAI_NEURO_HOST_CLI_COMMAND_H
#define PL_SOFTAI_NEURO_HOST_CLI_COMMAND_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Command (GoF): one CLI action.
 */
typedef int (*pl_softai_neuro_cli_command_fn)(int argc, char **argv);

typedef struct pl_softai_neuro_cli_command {
    const char *name;
    const char *help;
    pl_softai_neuro_cli_command_fn execute;
} pl_softai_neuro_cli_command;

/** Finder over registered Command objects (no behavior flip-flags). */
const pl_softai_neuro_cli_command *pl_softai_neuro_cli_command_find(const char *name);

const pl_softai_neuro_cli_command *pl_softai_neuro_cli_commands(size_t *out_count);

#ifdef __cplusplus
}
#endif

#endif /* PL_SOFTAI_NEURO_HOST_CLI_COMMAND_H */
