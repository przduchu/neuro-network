#include <pl/softai/neuro/mlp/mlp.h>
#include <pl/softai/neuro/mlp/mlp_train.h>
#include <pl/softai/neuro/support/test_assert.h>

int main(void)
{
    size_t sizes[3] = {2, 3, 1};
    pl_softai_neuro_mlp *mlp;
    const float x[2] = {1.0f, 0.0f};
    const float t[1] = {1.0f};
    float y0 = 0.f;
    float y1 = 0.f;
    pl_softai_neuro_mlp_train_command command;
    int i;

    mlp = pl_softai_neuro_mlp_create_sigmoid(sizes, 3, 7U);
    pl_softai_neuro_test_expect("create", mlp != NULL);
    if (mlp == NULL) {
        return pl_softai_neuro_test_summary("test_mlp_train_command");
    }

    pl_softai_neuro_mlp_forward(mlp, x, 2, &y0, 1);
    command = pl_softai_neuro_mlp_train_command_sgd(mlp, x, 2, t, 1, 0.5f);
    pl_softai_neuro_test_expect("command.execute set", command.execute != NULL);

    for (i = 0; i < 200; ++i) {
        pl_softai_neuro_test_expect(
            "execute step",
            command.execute(&command) == 0);
    }

    pl_softai_neuro_mlp_forward(mlp, x, 2, &y1, 1);
    pl_softai_neuro_test_expect("loss decreased toward target", y1 > y0);
    pl_softai_neuro_test_expect("near target", y1 > 0.7f);

    pl_softai_neuro_mlp_destroy(mlp);
    return pl_softai_neuro_test_summary("test_mlp_train_command");
}
