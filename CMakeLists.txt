cmake_minimum_required(VERSION 3.17)

project(bpnn VERSION 1.3.0 LANGUAGES C)
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/utf-8)
endif()

set(
    SRCS
    src/bpnn.h
    src/bpnn.c
)
add_library(${PROJECT_NAME} STATIC ${SRCS})

target_include_directories(${PROJECT_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

option(BPNN_BUILD_EXAMPLE "Build examples" ON)
if(BPNN_BUILD_EXAMPLE)
    add_subdirectory(example)
endif()
