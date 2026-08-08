#include <cstring>

#include <pl/softai/neuro/host/cli_command.h>
#include <pl/softai/neuro/support/test_assert.h>

int main(void)
{
    size_t count = 0;
    const pl_softai_neuro_cli_command *commands = pl_softai_neuro_cli_commands(&count);
    const pl_softai_neuro_cli_command *devices;
    const pl_softai_neuro_cli_command *train;
    const pl_softai_neuro_cli_command *infer;
    size_t i;

    pl_softai_neuro_test_expect("commands != NULL", commands != NULL);
    const pl_softai_neuro_cli_command *demo;

    pl_softai_neuro_test_expect("at least 4 commands", count >= 4U);

    demo = pl_softai_neuro_cli_command_find("demo");
    devices = pl_softai_neuro_cli_command_find("devices");
    train = pl_softai_neuro_cli_command_find("train-xor");
    infer = pl_softai_neuro_cli_command_find("infer");

    pl_softai_neuro_test_expect("find demo", demo != nullptr && demo->execute != nullptr);
    pl_softai_neuro_test_expect("find devices", devices != nullptr && devices->execute != nullptr);
    pl_softai_neuro_test_expect("find train-xor", train != nullptr && train->execute != nullptr);
    pl_softai_neuro_test_expect("find infer", infer != nullptr && infer->execute != nullptr);
    pl_softai_neuro_test_expect(
        "unknown command",
        pl_softai_neuro_cli_command_find("no-such-command") == nullptr);
    pl_softai_neuro_test_expect(
        "null name",
        pl_softai_neuro_cli_command_find(nullptr) == nullptr);

    for (i = 0; i < count; ++i) {
        pl_softai_neuro_test_expect("command name set", commands[i].name != nullptr);
        pl_softai_neuro_test_expect("command execute set", commands[i].execute != nullptr);
    }

    return pl_softai_neuro_test_summary("test_cli_commands");
}
