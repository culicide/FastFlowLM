# flux2_dit_step: C++ bf16-grid DiT vs golden set. No NPU, no XRT.
#   cmake -S src/test/flux2_dit_step -B build-dit -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-dit && ./build-dit/test_flux2_dit_step --weights <dit_bf16> --golden <dir> --steps 4
cmake_minimum_required(VERSION 3.22)
project(flux2_dit_step_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_flux2_dit_step
    test_flux2_dit_step.cpp
    "${FLM_SOURCE_DIR}/common/flux2/flux2_dit.cpp"
    "${FLM_SOURCE_DIR}/common/flux2/flux2_vae.cpp")
target_include_directories(test_flux2_dit_step PRIVATE
    "${FLM_SOURCE_DIR}/include"
    "${FLM_SOURCE_DIR}/common/flux2")

find_package(Threads REQUIRED)
target_link_libraries(test_flux2_dit_step PRIVATE Threads::Threads)

option(FLM_DIT_NATIVE "Build the DiT test with -march=native (Zen 5: enables AVX-512)" ON)
if(FLM_DIT_NATIVE)
    target_compile_options(test_flux2_dit_step PRIVATE -O3 -march=native -ffp-contract=off)
else()
    target_compile_options(test_flux2_dit_step PRIVATE -O3 -ffp-contract=off)
endif()

# NPU backend (WP3.4): -DFLUX2_NPU=ON -DFLUX2_XRT_ROOT=<xrt-root> -DFLUX2_KIT=<FLM_Xclbin>
option(FLUX2_NPU "Enable NPU backend (XRT) for the flux2 DiT" OFF)
if(FLUX2_NPU)
    target_sources(test_flux2_dit_step PRIVATE "${FLM_SOURCE_DIR}/common/flux2/flux2_npu_engine.cpp")
    target_compile_definitions(test_flux2_dit_step PRIVATE FLM_FLUX2_NPU)
    target_compile_options(test_flux2_dit_step PRIVATE -fopenmp)
    target_link_options(test_flux2_dit_step PRIVATE -fopenmp)
    target_include_directories(test_flux2_dit_step PRIVATE
        "${FLUX2_XRT_ROOT}/usr/include"
        "${FLUX2_XRT_ROOT}/usr/include/xrt"
        "${FLUX2_KIT}/host_common"
        "${FLUX2_KIT}/host_common/npu_utils"
        "${FLUX2_KIT}/bfp16_gemm/host"
        "${FLUX2_KIT}/VisionAttention/hostAttention_whoel_array/host")
    target_link_directories(test_flux2_dit_step PRIVATE "${FLUX2_XRT_ROOT}/usr/lib/x86_64-linux-gnu")
    target_link_libraries(test_flux2_dit_step PRIVATE xrt_coreutil
        "${FLUX2_XRT_ROOT}/usr/lib/x86_64-linux-gnu/libaiebu.a")
    set_target_properties(test_flux2_dit_step PROPERTIES
        BUILD_RPATH "${FLUX2_XRT_ROOT}/usr/lib/x86_64-linux-gnu")
endif()

enable_testing()
add_test(NAME test_flux2_dit_step COMMAND test_flux2_dit_step)
