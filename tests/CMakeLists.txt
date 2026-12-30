include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
# On Windows/MSVC, stop GoogleTest from overriding the parent project's runtime settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(vortexdb_tests
    core/collection_test.cpp
    core/collection_search_test.cpp
    core/distance_test.cpp
    core/brute_force_index_test.cpp
    core/hnsw_node_test.cpp
    core/hnsw_index_test.cpp
    core/sq8_test.cpp
    core/filter_test.cpp
    core/filtered_search_test.cpp
    storage/binary_io_test.cpp
    storage/vector_serializer_test.cpp
    storage/collection_storage_test.cpp
    storage/crc32_test.cpp
    storage/wal_test.cpp
    storage/durable_collection_test.cpp
    storage/crash_test.cpp
    storage/file_lock_test.cpp
    storage/fair_shared_mutex_test.cpp
    storage/database_test.cpp
)

target_link_libraries(vortexdb_tests
    PRIVATE
        vortex::core
        GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(vortexdb_tests)
