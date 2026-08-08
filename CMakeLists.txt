cmake_minimum_required(VERSION 3.20)
project(neuro-network LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

enable_testing()

set(NN_MAIN_DIR ${CMAKE_SOURCE_DIR}/src/main)
set(NN_TEST_DIR ${CMAKE_SOURCE_DIR}/src/test)

add_library(pl_softai_neuro_neuron STATIC
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/neuron.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/neuron_factory.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/activation_step.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/activation_sigmoid.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/learn.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/learn_perceptron.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/learn_delta.c
    ${NN_MAIN_DIR}/pl/softai/neuro/layer/layer.c
    ${NN_MAIN_DIR}/pl/softai/neuro/layer/layer_factory.c
)

target_include_directories(pl_softai_neuro_neuron
    PUBLIC
        ${NN_MAIN_DIR}
)

target_link_libraries(pl_softai_neuro_neuron PUBLIC m)

function(nn_add_test name source)
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE ${NN_TEST_DIR})
    target_link_libraries(${name} PRIVATE pl_softai_neuro_neuron)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

nn_add_test(test_neuron_forward
    ${NN_TEST_DIR}/pl/softai/neuro/neuron/test_neuron_forward.c)

nn_add_test(test_neuron_learn_perceptron
    ${NN_TEST_DIR}/pl/softai/neuro/neuron/test_neuron_learn_perceptron.c)

nn_add_test(test_neuron_learn_delta
    ${NN_TEST_DIR}/pl/softai/neuro/neuron/test_neuron_learn_delta.c)

nn_add_test(test_neuron_learn_command
    ${NN_TEST_DIR}/pl/softai/neuro/neuron/test_neuron_learn_command.c)

nn_add_test(test_layer_forward
    ${NN_TEST_DIR}/pl/softai/neuro/layer/test_layer_forward.c)
