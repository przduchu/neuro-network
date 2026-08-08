add_library(pl_softai_neuro_neuron STATIC
    src/pl/softai/neuro/neuron/neuron.c
    src/pl/softai/neuro/neuron/neuron_factory.c
    src/pl/softai/neuro/neuron/activation_step.c
    src/pl/softai/neuro/neuron/activation_sigmoid.c
    src/pl/softai/neuro/neuron/learn.c
    src/pl/softai/neuro/neuron/learn_perceptron.c
    src/pl/softai/neuro/neuron/learn_delta.c
)

target_include_directories(pl_softai_neuro_neuron
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(pl_softai_neuro_neuron PUBLIC m)

add_executable(test_neuron_forward
    tests/test_neuron_forward.c
)
target_link_libraries(test_neuron_forward PRIVATE pl_softai_neuro_neuron)
add_test(NAME neuron_forward COMMAND test_neuron_forward)

add_executable(test_neuron_learn
    tests/test_neuron_learn.c
)
target_link_libraries(test_neuron_learn PRIVATE pl_softai_neuro_neuron)
add_test(NAME neuron_learn COMMAND test_neuron_learn)
