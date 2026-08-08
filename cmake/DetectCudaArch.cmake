# Auto-detect CUDA architectures for the build host.
# Prefers native GPU arch; falls back to a practical set covering recent NVIDIA GPUs.

function(nn_detect_cuda_architectures out_var)
    set(_archs "")

    # CMake 3.24+: compile for the GPU(s) on this machine.
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
        set(_archs "native")
    endif()

    if(_archs STREQUAL "")
        find_program(NN_NVIDIA_SMI nvidia-smi)
        if(NN_NVIDIA_SMI)
            execute_process(
                COMMAND ${NN_NVIDIA_SMI}
                        --query-gpu=compute_cap
                        --format=csv,noheader
                OUTPUT_VARIABLE _caps
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
                RESULT_VARIABLE _smi_rc
            )
            if(_smi_rc EQUAL 0 AND NOT _caps STREQUAL "")
                string(REPLACE "\n" ";" _cap_list "${_caps}")
                set(_parsed "")
                foreach(_cap IN LISTS _cap_list)
                    string(STRIP "${_cap}" _cap)
                    if(_cap MATCHES "^([0-9]+)\\.([0-9]+)$")
                        set(_maj "${CMAKE_MATCH_1}")
                        set(_min "${CMAKE_MATCH_2}")
                        list(APPEND _parsed "${_maj}${_min}")
                    endif()
                endforeach()
                list(REMOVE_DUPLICATES _parsed)
                if(NOT _parsed STREQUAL "")
                    set(_archs "${_parsed}")
                endif()
            endif()
        endif()
    endif()

    if(_archs STREQUAL "")
        # Portable fat binary for common datacenter/consumer GPUs (incl. 4090=89).
        set(_archs "75;80;86;89;90")
    endif()

    set(${out_var} "${_archs}" PARENT_SCOPE)
    message(STATUS "CUDA architectures auto-selected: ${_archs}")
endfunction()
