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
)

target_include_directories(pl_softai_neuro_neuron
    PUBLIC
        ${NN_MAIN_DIR}
)

target_link_libraries(pl_softai_neuro_neuron PUBLIC m)

add_executable(test_neuron_forward
    ${NN_TEST_DIR}/pl/softai/neuro/neuron/test_neuron_forward.c
)
target_link_libraries(test_neuron_forward PRIVATE pl_softai_neuro_neuron)
add_test(NAME neuron_forward COMMAND test_neuron_forward)

add_executable(test_neuron_learn
    ${NN_TEST_DIR}/pl/softai/neuro/neuron/test_neuron_learn.c
)
target_link_libraries(test_neuron_learn PRIVATE pl_softai_neuro_neuron)
add_test(NAME neuron_learn COMMAND test_neuron_learn)
