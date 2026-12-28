# flux2_http_integration: end-to-end POST /v1/images/generations test harness.
#   cmake -S src/test/flux2_http_integration -B build-http -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-http
#   ./build-http/run_test.sh <assets_dir> <ref_512.png> [port]
cmake_minimum_required(VERSION 3.22)
project(flux2_http_integration_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")
set(FLM_SERVER_DIR "${FLM_SOURCE_DIR}/server")
set(FLM_FLUX2_DIR "${FLM_SOURCE_DIR}/common/flux2")

set(FLM_FLUX2_SOURCES
    "${FLM_SOURCE_DIR}/server/image_core.cpp"
    "${FLM_FLUX2_DIR}/flux2_engine.cpp"
    "${FLM_FLUX2_DIR}/flux2_dit.cpp"
    "${FLM_FLUX2_DIR}/flux2_vae.cpp"
    "${FLM_FLUX2_DIR}/flux2_text_engine.cpp"
    "${FLM_FLUX2_DIR}/flux2_qwen_tokenizer.cpp"
    "${FLM_SOURCE_DIR}/include/lodepng/lodepng.cpp")

add_executable(test_flux2_http_server test_flux2_http_server.cpp ${FLM_FLUX2_SOURCES})
target_include_directories(test_flux2_http_server PRIVATE
    "${FLM_SOURCE_DIR}/include" "${FLM_SERVER_DIR}" "${FLM_FLUX2_DIR}")

add_executable(check_png check_png.cpp)
target_include_directories(check_png PRIVATE "${FLM_SOURCE_DIR}/include" "${FLM_SERVER_DIR}")
target_sources(check_png PRIVATE "${FLM_SOURCE_DIR}/include/lodepng/lodepng.cpp")

find_package(Threads REQUIRED)
target_link_libraries(test_flux2_http_server PRIVATE Threads::Threads)

# NPU backend (WP3.4): -DFLUX2_NPU=ON -DFLUX2_XRT_ROOT=<xrt-root> -DFLUX2_KIT=<FLM_Xclbin>
option(FLUX2_NPU "Enable NPU backend (XRT) for the flux2 DiT" OFF)
if(FLUX2_NPU)
    target_sources(test_flux2_http_server PRIVATE "${FLM_FLUX2_DIR}/flux2_npu_engine.cpp")
    target_compile_definitions(test_flux2_http_server PRIVATE FLM_FLUX2_NPU)
    target_compile_options(test_flux2_http_server PRIVATE -fopenmp)
    target_link_options(test_flux2_http_server PRIVATE -fopenmp)
    target_include_directories(test_flux2_http_server PRIVATE
        "${FLUX2_XRT_ROOT}/usr/include" "${FLUX2_XRT_ROOT}/usr/include/xrt"
        "${FLUX2_KIT}/host_common" "${FLUX2_KIT}/host_common/npu_utils"
        "${FLUX2_KIT}/bfp16_gemm/host"
        "${FLUX2_KIT}/VisionAttention/hostAttention_whoel_array/host")
    target_link_directories(test_flux2_http_server PRIVATE "${FLUX2_XRT_ROOT}/usr/lib/x86_64-linux-gnu")
    target_link_libraries(test_flux2_http_server PRIVATE xrt_coreutil
        "${FLUX2_XRT_ROOT}/usr/lib/x86_64-linux-gnu/libaiebu.a")
    set_target_properties(test_flux2_http_server PROPERTIES
        BUILD_RPATH "${FLUX2_XRT_ROOT}/usr/lib/x86_64-linux-gnu")
endif()

option(FLM_HTTP_NATIVE "Build with -march=native (Zen 5: enables AVX-512)" ON)
if(FLM_HTTP_NATIVE)
    target_compile_options(test_flux2_http_server PRIVATE -O3 -march=native -ffp-contract=off)
else()
    target_compile_options(test_flux2_http_server PRIVATE -O3 -ffp-contract=off)
endif()

configure_file(run_test.sh run_test.sh COPYONLY)
file(CHMOD "${CMAKE_CURRENT_BINARY_DIR}/run_test.sh" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
