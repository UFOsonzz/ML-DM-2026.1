cmake_minimum_required(VERSION 3.25)
project(helmet_hog_svm LANGUAGES CXX)

option(HELMET_NATIVE "Optimize for this CPU" OFF)
option(HELMET_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
option(HELMET_FAST_ANGLE "Use atan lookup for HOG" OFF)
option(HELMET_OPENMP "Enable OpenMP" ON)

add_library(helmet INTERFACE)
target_compile_features(helmet INTERFACE cxx_std_23)
target_include_directories(helmet INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_options(helmet INTERFACE -Wall -Wextra -Wpedantic)

if(HELMET_OPENMP)
    find_package(OpenMP REQUIRED)
    target_link_libraries(helmet INTERFACE OpenMP::OpenMP_CXX)
else()
    target_compile_options(helmet INTERFACE -Wno-unknown-pragmas)
endif()

if(HELMET_NATIVE)
    target_compile_options(helmet INTERFACE -march=native)
endif()

if(HELMET_SANITIZE)
    target_compile_options(helmet INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(helmet INTERFACE -fsanitize=address,undefined)
endif()

if(HELMET_FAST_ANGLE)
    target_compile_definitions(helmet INTERFACE HELMET_FAST_ANGLE=1)
endif()

add_executable(helmet_cli src/main.cpp)
target_link_libraries(helmet_cli PRIVATE helmet)

add_executable(propose_cli src/propose.cpp)
target_link_libraries(propose_cli PRIVATE helmet)

add_executable(roi_cli src/roi.cpp)
target_link_libraries(roi_cli PRIVATE helmet)

add_executable(hybrid_features_cli src/hybrid_features.cpp)
target_link_libraries(hybrid_features_cli PRIVATE helmet)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
