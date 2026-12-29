# flux2_vae_decode: C++ fp32 VAE decoder vs golden set. No NPU, no XRT.
#   cmake -S src/test/flux2_vae_decode -B build-vae -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-vae && ./build-vae/test_flux2_vae_decode --weights <dir> --golden <dir>
cmake_minimum_required(VERSION 3.22)
project(flux2_vae_decode_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_flux2_vae_decode
    test_flux2_vae_decode.cpp
    "${FLM_SOURCE_DIR}/common/flux2/flux2_vae.cpp"
    "${FLM_SOURCE_DIR}/include/lodepng/lodepng.cpp")
target_include_directories(test_flux2_vae_decode PRIVATE
    "${FLM_SOURCE_DIR}/include"
    "${FLM_SOURCE_DIR}/server"
    "${FLM_SOURCE_DIR}/common/flux2")

find_package(Threads REQUIRED)
target_link_libraries(test_flux2_vae_decode PRIVATE Threads::Threads)

option(FLM_VAE_NATIVE "Build the VAE test with -march=native (Zen 5: enables AVX-512 + bf16)" ON)
if(FLM_VAE_NATIVE)
    target_compile_options(test_flux2_vae_decode PRIVATE -O3 -march=native -ffp-contract=off)
else()
    target_compile_options(test_flux2_vae_decode PRIVATE -O3 -ffp-contract=off)
endif()

enable_testing()
add_test(NAME test_flux2_vae_decode COMMAND test_flux2_vae_decode)
