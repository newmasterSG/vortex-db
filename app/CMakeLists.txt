add_executable(vortexdb
    main.cpp
)

target_link_libraries(vortexdb
    PRIVATE vortex::core
)
