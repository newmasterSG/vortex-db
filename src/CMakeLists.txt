add_library(vortex_core
    core/collection.cpp
    core/distance.cpp
    core/vector.cpp
    core/index/brute_force_index.cpp
    storage/collection_storage.cpp
    storage/vector_serializer.cpp
    core/index/hnsw_node.cpp
    core/index/hnsw_index.cpp
    storage/file_sync.cpp
    storage/wal.cpp
    storage/crc32.cpp
)

add_library(vortex::core ALIAS vortex_core)

target_include_directories(vortex_core
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)
