cmake_minimum_required(VERSION 3.25)
set(CMAKE_CXX_STANDARD 20)
project(fhe LANGUAGES CXX)

set(FIDESLIB_PREFIX "$ENV{HOME}/fideslib-install" CACHE PATH "FIDESlib install prefix")
set(OPENFHE_PREFIX "$ENV{HOME}/openfhe-install" CACHE PATH "OpenFHE install prefix")
list(APPEND CMAKE_PREFIX_PATH "${FIDESLIB_PREFIX}")
set(CUDA_PATH "/usr/local/cuda")
set(CUDAToolkit_ROOT "/usr/local/cuda")
find_package(fideslib REQUIRED CONFIG HINTS "${FIDESLIB_PREFIX}")

if (fideslib_FOUND)
    message(STATUS "FOUND PACKAGE FIDESlib")
else()
    message(FATAL_ERROR "PACKAGE FIDESlib NOT FOUND")
endif()

set(CMAKE_CXX_COMPILER ${FIDESLIB_CXX_COMPILER})
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FIDESLIB_CXX_FLAGS}")

set(MY_OPENFHE_ROOT "${OPENFHE_PREFIX}")
include_directories(${MY_OPENFHE_ROOT}/include/openfhe)
include_directories(${MY_OPENFHE_ROOT}/include/openfhe/pke)
include_directories(${MY_OPENFHE_ROOT}/include/openfhe/core)
include_directories(${MY_OPENFHE_ROOT}/include/openfhe/binfhe)
include_directories(${MY_OPENFHE_ROOT}/include)
include_directories(${FIDESLIB_INCLUDE_PATH})
include_directories("${FIDESLIB_PREFIX}/include")
include_directories("/usr/local/cuda/include")

add_executable(t1_3_toy t1_3_toy.cpp)
target_link_libraries(t1_3_toy PRIVATE fideslib::fideslib)

add_executable(t1_4_probe t1_4_probe.cpp)
target_link_libraries(t1_4_probe PRIVATE fideslib::fideslib)

add_executable(t1_4b_probe t1_4b_probe.cpp)
target_link_libraries(t1_4b_probe PRIVATE fideslib::fideslib)

add_executable(t1_4c_probe t1_4c_probe.cpp)
target_link_libraries(t1_4c_probe PRIVATE fideslib::fideslib)

add_executable(t1_5_params_probe t1_5_params_probe.cpp)
target_link_libraries(t1_5_params_probe PRIVATE fideslib::fideslib)

add_executable(t1_6_probe t1_6_probe.cpp)
target_link_libraries(t1_6_probe PRIVATE fideslib::fideslib)

add_executable(t1_7_probe t1_7_probe.cpp)
target_link_libraries(t1_7_probe PRIVATE fideslib::fideslib)

add_executable(t1_8_probe t1_8_probe.cpp)
target_link_libraries(t1_8_probe PRIVATE fideslib::fideslib)

add_executable(t1_9_probe t1_9_probe.cpp)
target_link_libraries(t1_9_probe PRIVATE fideslib::fideslib)

add_executable(t1_10_probe t1_10_probe.cpp)
target_link_libraries(t1_10_probe PRIVATE fideslib::fideslib)

add_executable(t3_1_matmul t3_1_matmul.cpp)
target_link_libraries(t3_1_matmul PRIVATE fideslib::fideslib)

add_executable(t3_2_qk t3_2_qk.cpp)
target_link_libraries(t3_2_qk PRIVATE fideslib::fideslib)

add_executable(r1 r1.cpp)
target_link_libraries(r1 PRIVATE fideslib::fideslib)
set_target_properties(r1 PROPERTIES OUTPUT_NAME r1_bench)

add_executable(ln_probe ln_probe.cpp)
target_link_libraries(ln_probe PRIVATE fideslib::fideslib)

if(TRACE_LAYER)
    target_compile_definitions(r1 PRIVATE TRACE_LAYER)
    target_link_libraries(r1 PRIVATE /usr/local/cuda/lib64/libcupti.so)
endif()
