cmake_minimum_required(VERSION 3.18)
project(veltn_kernel LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_program(VELTN_NVCC_BIN nvcc)
if(VELTN_NVCC_BIN)
    set(VELTN_DEFAULT_CUDA ON)
else()
    set(VELTN_DEFAULT_CUDA OFF)
endif()

find_program(VELTN_XCRUN_BIN xcrun)
if(APPLE AND VELTN_XCRUN_BIN)
    set(VELTN_DEFAULT_METAL ON)
else()
    set(VELTN_DEFAULT_METAL OFF)
endif()

option(VELTN_ENABLE_CUDA "Build optional CUDA backend (auto-enabled when nvcc is found)" ${VELTN_DEFAULT_CUDA})
option(VELTN_ENABLE_METAL "Build optional Apple Metal backend (auto-enabled on macOS when xcrun is found)" ${VELTN_DEFAULT_METAL})
option(VELTN_ENABLE_SANITIZERS "Enable ASan/UBSan for fuzz & parser verification" OFF)

find_package(Threads REQUIRED)

add_library(veltn_core SHARED native/veltn_core.c)
add_library(veltn_vk SHARED native/veltn_vk_gguf.c)

if(NOT MSVC)
    target_compile_options(veltn_core PRIVATE -O3 -fPIC)
    target_compile_options(veltn_vk PRIVATE -O3 -fPIC)
    target_link_libraries(veltn_core PRIVATE m Threads::Threads)
    target_link_libraries(veltn_vk PRIVATE m Threads::Threads)
endif()

if(VELTN_ENABLE_CUDA)
    enable_language(CUDA)
    add_library(veltn_vk_cuda SHARED native/backends/vk_cuda.cu)
    target_compile_features(veltn_vk_cuda PRIVATE cuda_std_17)
endif()

if(VELTN_ENABLE_METAL AND APPLE)
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/vk_metal.metallib
        COMMAND xcrun -sdk macosx metal -c ${CMAKE_CURRENT_SOURCE_DIR}/native/backends/vk_metal.metal -o ${CMAKE_CURRENT_BINARY_DIR}/vk_metal.air
        COMMAND xcrun -sdk macosx metallib ${CMAKE_CURRENT_BINARY_DIR}/vk_metal.air -o ${CMAKE_CURRENT_BINARY_DIR}/vk_metal.metallib
        DEPENDS native/backends/vk_metal.metal
    )
    add_custom_target(veltn_vk_metal ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/vk_metal.metallib)
endif()

add_executable(fuzz_gguf_tokenizer native/fuzz_gguf_tokenizer.c)
if(NOT MSVC)
    target_link_libraries(fuzz_gguf_tokenizer PRIVATE m Threads::Threads)
    if(VELTN_ENABLE_SANITIZERS)
        target_compile_options(fuzz_gguf_tokenizer PRIVATE -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(fuzz_gguf_tokenizer PRIVATE -fsanitize=address,undefined)
    endif()
endif()

enable_testing()
add_test(NAME vk_gguf_fuzz COMMAND fuzz_gguf_tokenizer)
