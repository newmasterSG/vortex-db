add_library(vortex_core
    core/collection.cpp
    core/cpu_features.cpp
    core/distance.cpp
    core/vector.cpp
    core/filter.cpp
    core/index/index.cpp
    core/index/brute_force_index.cpp
    storage/collection_storage.cpp
    storage/vector_serializer.cpp
    core/index/hnsw_node.cpp
    core/index/hnsw_index.cpp
    core/index/sq8_codes.cpp
    storage/file_sync.cpp
    storage/wal.cpp
    storage/crc32.cpp
    storage/durable_collection.cpp
    storage/fail_point.cpp
    storage/file_lock.cpp
    storage/database.cpp
)

add_library(vortex::core ALIAS vortex_core)

# HNSW builds with several threads; on Linux that needs the pthread library.
find_package(Threads REQUIRED)
target_link_libraries(vortex_core PUBLIC Threads::Threads)

target_include_directories(vortex_core
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)
