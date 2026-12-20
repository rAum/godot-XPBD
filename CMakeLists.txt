cmake_minimum_required(VERSION 3.21)

# Must be set before project() / target creation so xpbd_core and godot-cpp share identical MSVC CRT (/MT)
if(WIN32 AND NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded" CACHE STRING "Static MSVC runtime matching godot-cpp")
endif()

project(godot_xpbd_physics VERSION 0.7.4 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(XPBD_BUILD_GDEXTENSION "Build Godot 4.7+ GDExtension shared library" ON)
option(XPBD_BUILD_TESTS "Build standalone C++ unit tests and Steam Deck benchmarks" ON)
option(XPBD_STEAMDECK_OPT "Enable Steam Deck Zen 2 (x86-64-v3 / AVX2 + FMA) SIMD tuning" OFF)

# -----------------------------------------------------------------------------
# Pure C++20 XPBD Core Static Library (zero Godot dependency)
# -----------------------------------------------------------------------------
add_library(xpbd_core STATIC
    src/core/job_system.cpp
    src/core/spatial_hash.cpp
    src/core/graph_coloring.cpp
    src/core/xpbd_solver.cpp
    src/core/xpbd_rigid_ragdoll.cpp
    src/core/pbf_fluid_solver.cpp
    src/core/mesh_generators.cpp
    src/core/vertex_packer.cpp
    src/core/voronoi_fracture.cpp
    src/core/mesh_fracture_sdf.cpp
    src/core/mesh_slicer.cpp
    src/core/structural_destruction.cpp
    src/core/debris_pool.cpp
    src/core/pose_clip.cpp
    src/core/pose_rig.cpp
)

target_include_directories(xpbd_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

set_target_properties(xpbd_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

find_package(Threads REQUIRED)
target_link_libraries(xpbd_core PUBLIC Threads::Threads)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(xpbd_core PRIVATE
        -Wall -Wextra -Wpedantic
        # Full SIMD/FMA/reciprocal throughput while strictly preserving IEEE NaN/Inf checks (no -ffinite-math-only)
        $<$<CONFIG:Release>:-O3 -fno-math-errno -fno-trapping-math -fno-signed-zeros -freciprocal-math -ffp-contract=fast>
    )
    if(XPBD_STEAMDECK_OPT AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        # Steam Deck APU is AMD Zen 2 (AVX2, FMA, BMI2). -march=x86-64-v3 accelerates Steam Deck & modern x86_64 PCs.
        target_compile_options(xpbd_core PRIVATE -march=x86-64-v3 -mtune=znver2)
    endif()
elseif(MSVC)
    target_compile_definitions(xpbd_core PUBLIC NOMINMAX _CRT_SECURE_NO_WARNINGS)
    # Use /fp:precise (not /fp:fast) so std::isfinite() NaN firewall stays intact!
    target_compile_options(xpbd_core PRIVATE /W4 /wd4100 /wd4324 $<$<CONFIG:Release>:/O2 /fp:precise>)
    if(XPBD_STEAMDECK_OPT)
        target_compile_options(xpbd_core PRIVATE /arch:AVX2)
    endif()
endif()

# -----------------------------------------------------------------------------
# Godot 4.7+ GDExtension Shared Library
# -----------------------------------------------------------------------------
if(XPBD_BUILD_GDEXTENSION)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/godot-cpp/CMakeLists.txt")
        message(FATAL_ERROR "thirdparty/godot-cpp not found. Clone https://github.com/godotengine/godot-cpp into thirdparty/godot-cpp")
    endif()

    set(GODOTCPP_DEFAULT_API_VERSION "4.7" CACHE STRING "Target Godot GDExtension API version")
    if(GODOTCPP_TARGET STREQUAL "template_release")
        set(GODOTCPP_USE_HOT_RELOAD OFF CACHE BOOL "Disable hot reload in release builds" FORCE)
    else()
        set(GODOTCPP_USE_HOT_RELOAD ON CACHE BOOL "Enable GDExtension hot reload in debug")
    endif()
    add_subdirectory(thirdparty/godot-cpp EXCLUDE_FROM_ALL)

    add_library(xpbd_physics SHARED
        src/gpu/rd_fluid_compute.cpp
        src/gpu/rd_cloth_compute.cpp
        src/gpu/rd_debris_compute.cpp
        src/godot/xpbd_world.cpp
        src/godot/xpbd_cloth_node.cpp
        src/godot/xpbd_rope_node.cpp
        src/godot/xpbd_destructible_node.cpp
        src/godot/xpbd_destruction_node.cpp
        src/godot/xpbd_fluid_node.cpp
        src/godot/xpbd_jiggle_node.cpp
        src/godot/xpbd_softbody_node.cpp
        src/godot/xpbd_ragdoll_node.cpp
        src/godot/xpbd_pose_clip.cpp
        src/godot/xpbd_pose_rig.cpp
        src/godot/xpbd_pose_batch.cpp
        src/godot/xpbd_guided_chain.cpp
        src/godot/register_types.cpp
    )

    target_link_libraries(xpbd_physics PRIVATE xpbd_core godot::cpp)

    get_target_property(GODOTCPP_SUFFIX godot::cpp GODOTCPP_SUFFIX)
    if(NOT GODOTCPP_SUFFIX)
        get_target_property(GODOTCPP_SUFFIX godot-cpp GODOTCPP_SUFFIX)
    endif()

    set(XPBD_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/demo/addons/xpbd_physics/bin")

    set_target_properties(xpbd_physics PROPERTIES
        CXX_STANDARD 20
        CXX_EXTENSIONS OFF
        CXX_VISIBILITY_PRESET hidden
        POSITION_INDEPENDENT_CODE ON
        BUILD_RPATH_USE_ORIGIN ON
        LIBRARY_OUTPUT_DIRECTORY "$<1:${XPBD_OUTPUT_DIR}>"
        RUNTIME_OUTPUT_DIRECTORY "$<1:${XPBD_OUTPUT_DIR}>"
        PREFIX "lib"
        OUTPUT_NAME "xpbd_physics${GODOTCPP_SUFFIX}"
    )

    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(xpbd_physics PRIVATE
            -Wall -Wextra -Wno-unused-parameter
            $<$<CONFIG:Release>:-O3>
        )
        if(XPBD_STEAMDECK_OPT AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            target_compile_options(xpbd_physics PRIVATE -march=x86-64-v3 -mtune=znver2)
        endif()
    elseif(MSVC)
        target_compile_options(xpbd_physics PRIVATE /W3 /wd4100 /wd4244 /wd4267 $<$<CONFIG:Release>:/O2 /fp:precise>)
    endif()
endif()

# -----------------------------------------------------------------------------
# Standalone Unit Tests & Steam Deck Performance Benchmark
# -----------------------------------------------------------------------------
if(XPBD_BUILD_TESTS)
    enable_testing()

    add_executable(test_xpbd_core tests/test_xpbd_core.cpp)
    target_link_libraries(test_xpbd_core PRIVATE xpbd_core)
    add_test(NAME xpbd_core_unit_tests COMMAND test_xpbd_core)

    add_executable(test_stability_and_real_usecase tests/test_stability_and_real_usecase.cpp)
    target_link_libraries(test_stability_and_real_usecase PRIVATE xpbd_core)
    add_test(NAME xpbd_stability_and_usecase_tests COMMAND test_stability_and_real_usecase)

    add_executable(test_advanced_xpbd tests/test_advanced_xpbd.cpp)
    target_link_libraries(test_advanced_xpbd PRIVATE xpbd_core)
    add_test(NAME xpbd_advanced_softbody_ragdoll_tests COMMAND test_advanced_xpbd)

    add_executable(test_structural_destruction tests/test_structural_destruction.cpp)
    target_link_libraries(test_structural_destruction PRIVATE xpbd_core)
    add_test(NAME xpbd_structural_destruction_tests COMMAND test_structural_destruction)

    add_executable(test_pose_core tests/test_pose_core.cpp)
    target_link_libraries(test_pose_core PRIVATE xpbd_core)
    add_test(NAME xpbd_pose_core_tests COMMAND test_pose_core)

    add_executable(bench_steamdeck tests/bench_steamdeck.cpp)
    target_link_libraries(bench_steamdeck PRIVATE xpbd_core)

    add_executable(bench_pose tests/bench_pose.cpp)
    target_link_libraries(bench_pose PRIVATE xpbd_core)
endif()
