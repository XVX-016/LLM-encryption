cmake_minimum_required(VERSION 3.25)
set(CMAKE_CXX_STANDARD 20)
project(fhe LANGUAGES CXX)

list(APPEND CMAKE_PREFIX_PATH "/home/tanmmay/fideslib-install")
set(CUDA_PATH "/usr/local/cuda")
set(CUDAToolkit_ROOT "/usr/local/cuda")
find_package(fideslib REQUIRED CONFIG HINTS "/home/tanmmay/fideslib-install")

if (fideslib_FOUND)
    message(STATUS "FOUND PACKAGE FIDESlib")
else()
    message(FATAL_ERROR "PACKAGE FIDESlib NOT FOUND")
endif()

set(CMAKE_CXX_COMPILER ${FIDESLIB_CXX_COMPILER})
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FIDESLIB_CXX_FLAGS}")

set(MY_OPENFHE_ROOT "/home/tanmmay/openfhe-install")
include_directories(${MY_OPENFHE_ROOT}/include/openfhe)
include_directories(${MY_OPENFHE_ROOT}/include/openfhe/pke)
include_directories(${MY_OPENFHE_ROOT}/include/openfhe/core)
include_directories(${MY_OPENFHE_ROOT}/include/openfhe/binfhe)
include_directories(${MY_OPENFHE_ROOT}/include)
include_directories(${FIDESLIB_INCLUDE_PATH})
include_directories("/home/tanmmay/fideslib-install/include")
include_directories("/usr/local/cuda/include")

add_executable(t1_3_toy t1_3_toy.cpp)
target_link_libraries(t1_3_toy PRIVATE fideslib::fideslib)

add_executable(t1_4_probe t1_4_probe.cpp)
target_link_libraries(t1_4_probe PRIVATE fideslib::fideslib)

add_executable(t1_4b_probe t1_4b_probe.cpp)
target_link_libraries(t1_4b_probe PRIVATE fideslib::fideslib)

add_executable(t1_4c_probe t1_4c_probe.cpp)
target_link_libraries(t1_4c_probe PRIVATE fideslib::fideslib)
