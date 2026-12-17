cmake_minimum_required(VERSION 3.20)

project(VortexDB VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VORTEX_BUILD_TESTS "Build unit tests" ON)

add_subdirectory(src)   # library: vortex_core
add_subdirectory(app)   # executable: vortexdb

if(VORTEX_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
