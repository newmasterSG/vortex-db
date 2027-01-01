cmake_minimum_required(VERSION 3.20)

project(VortexDB VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VORTEX_BUILD_TESTS "Build unit tests" ON)

# Sanitizers (GCC / Clang only): -DVORTEX_SANITIZER=thread   finds data races
#                                -DVORTEX_SANITIZER=address  finds memory errors
# Applies to everything built after this line: the library, the demo and the tests.
set(VORTEX_SANITIZER "" CACHE STRING "Sanitizer to build with: thread, address, undefined (empty = none)")
if(VORTEX_SANITIZER)
    if(MSVC)
        message(FATAL_ERROR "VORTEX_SANITIZER needs GCC or Clang (MSVC has no ThreadSanitizer)")
    endif()
    add_compile_options(-fsanitize=${VORTEX_SANITIZER} -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=${VORTEX_SANITIZER})
endif()

add_subdirectory(src)   # library: vortex_core
add_subdirectory(app)   # executable: vortexdb
add_subdirectory(bench)

if(VORTEX_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
