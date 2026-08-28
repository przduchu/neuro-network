cmake_minimum_required(VERSION 3.20)
project(neuro-network LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()

set(NN_MAIN_DIR ${CMAKE_SOURCE_DIR}/src/main)
set(NN_TEST_DIR ${CMAKE_SOURCE_DIR}/src/test)

set(NN_CORE_SOURCES
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/neuron.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/neuron_factory.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/activation_step.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/activation_sigmoid.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/activation_tanh.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/activation_relu.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/learn.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/learn_perceptron.c
    ${NN_MAIN_DIR}/pl/softai/neuro/neuron/learn_delta.c
    ${NN_MAIN_DIR}/pl/softai/neuro/layer/layer.c
    ${NN_MAIN_DIR}/pl/softai/neuro/layer/layer_factory.c
    ${NN_MAIN_DIR}/pl/softai/neuro/layer/layer_compute_cpu.c
    ${NN_MAIN_DIR}/pl/softai/neuro/layer/layer_compute_gpu.c
    ${NN_MAIN_DIR}/pl/softai/neuro/layer/layer_compute_factory.c
    ${NN_MAIN_DIR}/pl/softai/neuro/mlp/mlp.c
    ${NN_MAIN_DIR}/pl/softai/neuro/mlp/mlp_train_backprop.c
    ${NN_MAIN_DIR}/pl/softai/neuro/mlp/mlp_train_sgd.c
    ${NN_MAIN_DIR}/pl/softai/neuro/mlp/mlp_train_bce.c
    ${NN_MAIN_DIR}/pl/softai/neuro/mlp/mlp_weight_decay.c
    ${NN_MAIN_DIR}/pl/softai/neuro/mlp/mlp_train_sgd_momentum.c
    ${NN_MAIN_DIR}/pl/softai/neuro/mlp/mlp_train_sgd_weighted.c
    ${NN_MAIN_DIR}/pl/softai/neuro/mlp/mlp_forward_hidden.c
    ${NN_MAIN_DIR}/pl/softai/neuro/engine/engine.c
    ${NN_MAIN_DIR}/pl/softai/neuro/serialize/weights.c
    ${NN_MAIN_DIR}/pl/softai/neuro/cpu/dot_scalar.c
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    list(APPEND NN_CORE_SOURCES
        ${NN_MAIN_DIR}/pl/softai/neuro/cpu/dot_neon.c)
endif()

# GPU GoF: Strategy + Abstract Factory + Facade (always).
list(APPEND NN_CORE_SOURCES
    ${NN_MAIN_DIR}/pl/softai/neuro/gpu/gpu_strategy_none.c
    ${NN_MAIN_DIR}/pl/softai/neuro/gpu/gpu_factory_auto.c
    ${NN_MAIN_DIR}/pl/softai/neuro/gpu/gpu_facade.c)

include(CheckLanguage)
include(${CMAKE_SOURCE_DIR}/cmake/DetectCudaArch.cmake)
check_language(CUDA)
set(NN_HAS_CUDA OFF)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(NN_HAS_CUDA ON)
    nn_detect_cuda_architectures(NN_CUDA_ARCHITECTURES)
    list(APPEND NN_CORE_SOURCES
        ${NN_MAIN_DIR}/pl/softai/neuro/gpu/gpu_strategy_cuda.cu)
    message(STATUS "CUDA toolkit detected — linking CUDA Strategy")
else()
    list(APPEND NN_CORE_SOURCES
        ${NN_MAIN_DIR}/pl/softai/neuro/gpu/gpu_strategy_cuda_absent.c)
    message(STATUS "CUDA toolkit not detected — CUDA Factory returns NULL; Abstract Factory picks none")
endif()

add_library(pl_softai_neuro STATIC ${NN_CORE_SOURCES})
target_include_directories(pl_softai_neuro PUBLIC ${NN_MAIN_DIR})
target_link_libraries(pl_softai_neuro PUBLIC m)
if(NN_HAS_CUDA)
    set_target_properties(pl_softai_neuro PROPERTIES CUDA_ARCHITECTURES "${NN_CUDA_ARCHITECTURES}")
endif()

# Shared library for external adapters (ctypes / FFI) — same sources, domain-free ABI.
add_library(pl_softai_neuro_shared SHARED ${NN_CORE_SOURCES})
target_include_directories(pl_softai_neuro_shared PUBLIC ${NN_MAIN_DIR})
target_link_libraries(pl_softai_neuro_shared PUBLIC m)
set_target_properties(pl_softai_neuro_shared PROPERTIES OUTPUT_NAME pl_softai_neuro)
if(NN_HAS_CUDA)
    set_target_properties(pl_softai_neuro_shared PROPERTIES CUDA_ARCHITECTURES "${NN_CUDA_ARCHITECTURES}")
endif()

# Keep old target name as alias for existing docs/scripts.
add_library(pl_softai_neuro_neuron ALIAS pl_softai_neuro)

add_executable(neuro_cli
    ${NN_MAIN_DIR}/pl/softai/neuro/host/cli_main.cpp
    ${NN_MAIN_DIR}/pl/softai/neuro/host/cli_commands.cpp)
target_link_libraries(neuro_cli PRIVATE pl_softai_neuro)

function(nn_add_test name source)
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE ${NN_TEST_DIR})
    target_link_libraries(${name} PRIVATE pl_softai_neuro)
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
nn_add_test(test_neuron_activations
    ${NN_TEST_DIR}/pl/softai/neuro/neuron/test_neuron_activations.c)
nn_add_test(test_layer_forward
    ${NN_TEST_DIR}/pl/softai/neuro/layer/test_layer_forward.c)
nn_add_test(test_layer_compute_factory
    ${NN_TEST_DIR}/pl/softai/neuro/layer/test_layer_compute_factory.c)
nn_add_test(test_mlp_xor
    ${NN_TEST_DIR}/pl/softai/neuro/mlp/test_mlp_xor.c)
nn_add_test(test_mlp_train_command
    ${NN_TEST_DIR}/pl/softai/neuro/mlp/test_mlp_train_command.c)
nn_add_test(test_engine_abi
    ${NN_TEST_DIR}/pl/softai/neuro/engine/test_engine_abi.c)
nn_add_test(test_engine_light_topology
    ${NN_TEST_DIR}/pl/softai/neuro/engine/test_engine_light_topology.c)
nn_add_test(test_engine_deep_topology
    ${NN_TEST_DIR}/pl/softai/neuro/engine/test_engine_deep_topology.c)
nn_add_test(test_engine_momentum
    ${NN_TEST_DIR}/pl/softai/neuro/engine/test_engine_momentum.c)
nn_add_test(test_engine_weighted
    ${NN_TEST_DIR}/pl/softai/neuro/engine/test_engine_weighted.c)
nn_add_test(test_engine_embed
    ${NN_TEST_DIR}/pl/softai/neuro/engine/test_engine_embed.c)
nn_add_test(test_engine_relu_bce
    ${NN_TEST_DIR}/pl/softai/neuro/engine/test_engine_relu_bce.c)
nn_add_test(test_engine_weight_decay
    ${NN_TEST_DIR}/pl/softai/neuro/engine/test_engine_weight_decay.c)
nn_add_test(test_weights_roundtrip
    ${NN_TEST_DIR}/pl/softai/neuro/serialize/test_weights_roundtrip.c)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    nn_add_test(test_dot_neon
        ${NN_TEST_DIR}/pl/softai/neuro/cpu/test_dot_neon.c)
endif()
nn_add_test(test_gpu_backend
    ${NN_TEST_DIR}/pl/softai/neuro/gpu/test_gpu_backend.c)
nn_add_test(test_gpu_strategy_factory
    ${NN_TEST_DIR}/pl/softai/neuro/gpu/test_gpu_strategy_factory.c)
nn_add_test(test_cli_commands
    ${NN_TEST_DIR}/pl/softai/neuro/host/test_cli_commands.cpp)
target_sources(test_cli_commands PRIVATE
    ${NN_MAIN_DIR}/pl/softai/neuro/host/cli_commands.cpp)

add_test(
    NAME test_cli_train_xor
    COMMAND bash ${NN_TEST_DIR}/pl/softai/neuro/host/test_cli_train_xor.sh)
set_tests_properties(test_cli_train_xor PROPERTIES DEPENDS neuro_cli)

add_test(
    NAME test_cli_demo
    COMMAND bash ${NN_TEST_DIR}/pl/softai/neuro/host/test_cli_demo.sh)
set_tests_properties(test_cli_demo PROPERTIES DEPENDS neuro_cli)
