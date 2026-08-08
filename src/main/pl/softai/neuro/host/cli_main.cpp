#include <cstdio>
#include <cstring>

#include <pl/softai/neuro/host/cli_command.h>

static void usage(const char *argv0)
{
    size_t n = 0;
    size_t i;
    const pl_softai_neuro_cli_command *commands = pl_softai_neuro_cli_commands(&n);
    std::fprintf(stderr, "Usage:\n");
    for (i = 0; i < n; ++i) {
        std::fprintf(stderr, "  %s %s\n", argv0, commands[i].name);
        if (commands[i].help != nullptr) {
            std::fprintf(stderr, "      %s\n", commands[i].help);
        }
    }
}

int main(int argc, char **argv)
{
    const pl_softai_neuro_cli_command *command;

    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }

    command = pl_softai_neuro_cli_command_find(argv[1]);
    if (command == nullptr || command->execute == nullptr) {
        usage(argv[0]);
        return 1;
    }
    return command->execute(argc, argv);
}
