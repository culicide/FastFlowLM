# flux2_text_tokenizer: C++ Qwen tokenizer validation vs golden input_ids.
#   cmake -S src/test/flux2_text_tokenizer -B build-tok && cmake --build build-tok
cmake_minimum_required(VERSION 3.22)
project(flux2_text_tokenizer_tests LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")
set(FLM_FLUX2_DIR "${FLM_SOURCE_DIR}/common/flux2")

add_executable(test_flux2_text_tokenizer
    test_flux2_text_tokenizer.cpp
    "${FLM_FLUX2_DIR}/flux2_qwen_tokenizer.cpp")
target_include_directories(test_flux2_text_tokenizer PRIVATE
    "${FLM_SOURCE_DIR}/include" "${FLM_FLUX2_DIR}")
target_compile_options(test_flux2_text_tokenizer PRIVATE -O2)
