# flux2_png_roundtrip: PNG encode/decode path for /v1/images/generations (lodepng only).
#   cmake -S src/test/flux2_png_roundtrip -B build-flux2-png && cmake --build build-flux2-png && ctest --test-dir build-flux2-png
cmake_minimum_required(VERSION 3.22)
project(flux2_png_roundtrip_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_flux2_png_roundtrip
    test_flux2_png_roundtrip.cpp
    "${FLM_SOURCE_DIR}/include/lodepng/lodepng.cpp")
target_include_directories(test_flux2_png_roundtrip PRIVATE
    "${FLM_SOURCE_DIR}/include"
    "${FLM_SOURCE_DIR}/server")

enable_testing()
add_test(NAME test_flux2_png_roundtrip COMMAND test_flux2_png_roundtrip)
