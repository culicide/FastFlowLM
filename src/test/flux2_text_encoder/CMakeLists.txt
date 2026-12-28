# flux2_text_encoder: Qwen3 prefill (27 layers) on the NPU vs golden prompt_embeds.
#   cmake -S src/test/flux2_text_encoder -B build-text -DCMAKE_BUILD_TYPE=Release \
#       -DFLUX2_NPU=ON -DFLUX2_XRT_ROOT=<xrt-root> -DFLUX2_KIT=<FLM_Xclbin>
#   cmake --build build-text
cmake_minimum_required(VERSION 3.22)
project(flux2_text_encoder_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_flux2_text_encoder
    test_flux2_text_encoder.cpp
    "${FLM_SOURCE_DIR}/common/flux2/flux2_text_engine.cpp"
    "${FLM_SOURCE_DIR}/common/flux2/flux2_qwen_tokenizer.cpp")
target_include_directories(test_flux2_text_encoder PRIVATE
    "${FLM_SOURCE_DIR}/include"
    "${FLM_SOURCE_DIR}/common/flux2")

find_package(Threads REQUIRED)
target_link_libraries(test_flux2_text_encoder PRIVATE Threads::Threads)

option(FLM_DIT_NATIVE "Build with -march=native (Zen 5: enables AVX-512)" ON)
if(FLM_DIT_NATIVE)
    target_compile_options(test_flux2_text_encoder PRIVATE -O3 -march=native -ffp-contract=off)
else()
    target_compile_options(test_flux2_text_encoder PRIVATE -O3 -ffp-contract=off)
endif()

# NPU backend: -DFLUX2_NPU=ON -DFLUX2_XRT_ROOT=<xrt-root> -DFLUX2_KIT=<FLM_Xclbin>
option(FLUX2_NPU "Enable NPU backend (XRT) for the flux2 text encoder" OFF)
if(FLUX2_NPU)
    target_sources(test_flux2_text_encoder PRIVATE "${FLM_SOURCE_DIR}/common/flux2/flux2_npu_engine.cpp")
    target_compile_definitions(test_flux2_text_encoder PRIVATE FLM_FLUX2_NPU)
    target_compile_options(test_flux2_text_encoder PRIVATE -fopenmp)
    target_link_options(test_flux2_text_encoder PRIVATE -fopenmp)
    target_include_directories(test_flux2_text_encoder PRIVATE
        "${FLUX2_XRT_ROOT}/usr/include"
        "${FLUX2_XRT_ROOT}/usr/include/xrt"
        "${FLUX2_KIT}/host_common"
        "${FLUX2_KIT}/host_common/npu_utils"
        "${FLUX2_KIT}/bfp16_gemm/host"
        "${FLUX2_KIT}/VisionAttention/hostAttention_whoel_array/host")
    target_link_directories(test_flux2_text_encoder PRIVATE "${FLUX2_XRT_ROOT}/usr/lib/x86_64-linux-gnu")
    target_link_libraries(test_flux2_text_encoder PRIVATE xrt_coreutil
        "${FLUX2_XRT_ROOT}/usr/lib/x86_64-linux-gnu/libaiebu.a")
    set_target_properties(test_flux2_text_encoder PROPERTIES
        BUILD_RPATH "${FLUX2_XRT_ROOT}/usr/lib/x86_64-linux-gnu")
endif()

enable_testing()
add_test(NAME test_flux2_text_encoder COMMAND test_flux2_text_encoder)
