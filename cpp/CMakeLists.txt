cmake_minimum_required(VERSION 3.16)
project(dronetrack_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(dronetrack_core SHARED
    src/image_ops.cpp
    src/irst.cpp
    src/motion.cpp
    src/tbd.cpp
    src/c_api.cpp
)
target_include_directories(dronetrack_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(dronetrack_core PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

enable_testing()
add_executable(test_dronetrack_core tests/test_core.cpp)
target_link_libraries(test_dronetrack_core PRIVATE dronetrack_core)
add_test(NAME dronetrack_core_tests COMMAND test_dronetrack_core)

# Optional standalone zero-Python ONNXRuntime edge binary.
set(ONNXRUNTIME_DIR "" CACHE PATH "Path to unpacked ONNXRuntime C++ directory (contains include/ and lib/)")
if(NOT ONNXRUNTIME_DIR)
    file(GLOB _ort_candidates "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-*")
    if(_ort_candidates)
        list(GET _ort_candidates 0 ONNXRUNTIME_DIR)
    endif()
endif()

if(ONNXRUNTIME_DIR AND EXISTS "${ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/onnx_detector.cpp")
    message(STATUS "Building standalone dronetrack_edge with ONNXRuntime at: ${ONNXRUNTIME_DIR}")
    add_executable(dronetrack_edge
        src/onnx_detector.cpp
        src/main_edge.cpp
    )
    target_link_libraries(dronetrack_edge PRIVATE dronetrack_core "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so")
    target_include_directories(dronetrack_edge PRIVATE "${ONNXRUNTIME_DIR}/include")
    set_target_properties(dronetrack_edge PROPERTIES
        BUILD_RPATH "${ONNXRUNTIME_DIR}/lib"
        INSTALL_RPATH "${ONNXRUNTIME_DIR}/lib"
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(dronetrack_edge PRIVATE -O3 -Wall -Wextra)
    endif()

    # The runner has no Python dependency. Only this optional CLI test uses it.
    find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
    find_program(FFMPEG_EXECUTABLE ffmpeg)
    find_program(FFPROBE_EXECUTABLE ffprobe)
    if(Python3_Interpreter_FOUND AND FFMPEG_EXECUTABLE AND FFPROBE_EXECUTABLE)
        add_test(NAME dronetrack_edge_video_io COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_video_io.py" "$<TARGET_FILE:dronetrack_edge>")
    endif()
else()
    message(STATUS "ONNXRuntime C++ not configured; built zero-dependency dronetrack_core + CTest suite only.")
endif()
