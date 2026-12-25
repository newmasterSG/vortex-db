add_executable(vortexdb_bench
    main.cpp
)

target_link_libraries(vortexdb_bench
    PRIVATE vortex::core
)