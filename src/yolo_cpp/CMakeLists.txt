cmake_minimum_required(VERSION 3.16)
project(yolo_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Compile stb image I/O once without strict warnings on third-party code
add_library(yolo_stb STATIC
    src/stb_impl.cpp
)
target_include_directories(yolo_stb PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_compile_options(yolo_stb PRIVATE -w)

# Core header-only / shared interface for our C++ Tiny-YOLO modules
add_library(yolo_core INTERFACE)
target_include_directories(yolo_core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
find_package(Threads REQUIRED)
target_compile_options(yolo_core INTERFACE -Wall -Wextra)
target_link_libraries(yolo_core INTERFACE yolo_stb Threads::Threads)

if(APPLE)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    target_link_libraries(yolo_core INTERFACE ${ACCELERATE_FRAMEWORK})
    target_compile_definitions(yolo_core INTERFACE
        USE_ACCELERATE
        ACCELERATE_NEW_LAPACK
    )
endif()

add_executable(grad_check src/grad_check.cpp)
target_link_libraries(grad_check PRIVATE yolo_core)

add_executable(train src/train.cpp)
target_link_libraries(train PRIVATE yolo_core)

add_executable(eval src/eval.cpp)
target_link_libraries(eval PRIVATE yolo_core)

add_executable(predict src/predict.cpp)
target_link_libraries(predict PRIVATE yolo_core)
