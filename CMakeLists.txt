cmake_minimum_required(VERSION 3.20)

if(POLICY CMP0072)
    cmake_policy(SET CMP0072 NEW)
endif()

project(RealTimeShadows LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(RTS_ENABLE_CLANG_TIDY "Enable clang-tidy static analysis during C++ builds" OFF)
option(RTS_ENABLE_OPTIX "Enable NVIDIA OptiX ray-traced hard shadow reference" ON)

function(rts_configure_static_analysis target_name)
    if(NOT RTS_ENABLE_CLANG_TIDY)
        return()
    endif()

    if(CMAKE_GENERATOR MATCHES "Visual Studio")
        set_target_properties(${target_name} PROPERTIES
            VS_GLOBAL_RunCodeAnalysis true
            VS_GLOBAL_EnableClangTidyCodeAnalysis true
            VS_GLOBAL_EnableMicrosoftCodeAnalysis false
        )
    else()
        find_program(RTS_CLANG_TIDY_EXE
            NAMES clang-tidy
            HINTS
                "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/Llvm/x64/bin"
                "C:/Program Files/LLVM/bin"
        )
        if(RTS_CLANG_TIDY_EXE)
            set_target_properties(${target_name} PROPERTIES
                CXX_CLANG_TIDY "${RTS_CLANG_TIDY_EXE}"
            )
        elseif(NOT _RTS_CLANG_TIDY_WARNING_SHOWN)
            message(WARNING "RTS_ENABLE_CLANG_TIDY is ON, but clang-tidy was not found.")
            set(_RTS_CLANG_TIDY_WARNING_SHOWN TRUE PARENT_SCOPE)
        endif()
    endif()
endfunction()

# Common dependencies
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)

find_package(FreeGLUT CONFIG QUIET)
if(TARGET FreeGLUT::freeglut)
    set(RTS_GLUT_TARGET FreeGLUT::freeglut)
elseif(TARGET FreeGLUT::freeglut_static)
    set(RTS_GLUT_TARGET FreeGLUT::freeglut_static)
else()
    find_package(GLUT REQUIRED)
    set(RTS_GLUT_TARGET GLUT::GLUT)
endif()

find_package(glm CONFIG REQUIRED)
find_package(tinyobjloader CONFIG REQUIRED)
find_path(STB_INCLUDE_DIRS "stb_image.h" REQUIRED)

# Shared C++/OpenGL library
add_library(RealTimeShadowsCommon STATIC
    src/AppUtils.cpp
    src/Pba2DCompute.cpp
    src/SceneLoader.cpp
    src/Mesh.cpp
    src/QuadTreeLightSource.cpp
    src/GLResources.cpp
)

set_target_properties(RealTimeShadowsCommon PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
rts_configure_static_analysis(RealTimeShadowsCommon)

target_include_directories(RealTimeShadowsCommon PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_include_directories(RealTimeShadowsCommon SYSTEM PUBLIC
    "${STB_INCLUDE_DIRS}"
)

target_compile_definitions(RealTimeShadowsCommon PUBLIC
    $<$<COMPILE_LANGUAGE:CXX>:RTS_SHADER_BASE_DIR="${CMAKE_CURRENT_SOURCE_DIR}">
    $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE NOMINMAX>
    $<$<PLATFORM_ID:Darwin>:GL_SILENCE_DEPRECATION>
)

target_link_libraries(RealTimeShadowsCommon PUBLIC
    OpenGL::GL
    GLEW::GLEW
    ${RTS_GLUT_TARGET}
    glm::glm
    tinyobjloader::tinyobjloader
)

# Unified RealTimeShadows application (Ray Tracing + Shadow Volumes + Hard Shadow Mapping + Soft Shadow Mapping)
add_executable(RealTimeShadows
    src/Main.cpp
    src/AppContext.cpp
    src/RayTracingRenderer.cpp
    src/ShadowVolumesRenderer.cpp
    src/CCShadowVolumesPipeline.cpp
    src/PerTriangleHSVPipeline.cpp
    src/ZPPlusPipeline.cpp
    src/AFSMPipeline.cpp
    src/RGSMPipeline.cpp
    src/SPSMPipeline.cpp
    src/HardShadowRenderer.cpp
    src/SoftShadowRenderer.cpp
)

set_target_properties(RealTimeShadows PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)
rts_configure_static_analysis(RealTimeShadows)
target_link_libraries(RealTimeShadows PRIVATE RealTimeShadowsCommon)

# Optional NVIDIA OptiX ray-traced hard shadow reference
set(RTS_HAS_OPTIX FALSE)
if(RTS_ENABLE_OPTIX)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        set(RTS_OPTIX_SEARCH_HINTS
            "${OPTIX_INCLUDE_DIR}"
            "$ENV{OptiX_INSTALL_DIR}/include"
            "$ENV{OPTIX_PATH}/include"
        )
        if(WIN32)
            file(GLOB RTS_OPTIX_SDK_DIRS "C:/ProgramData/NVIDIA Corporation/OptiX SDK */include")
            list(APPEND RTS_OPTIX_SEARCH_HINTS ${RTS_OPTIX_SDK_DIRS})
        endif()

        find_path(RTS_OPTIX_INCLUDE_DIR
            NAMES optix.h
            HINTS ${RTS_OPTIX_SEARCH_HINTS}
        )

        if(NOT RTS_OPTIX_INCLUDE_DIR)
            include(FetchContent)
            message(STATUS "OptiX headers not found locally; fetching NVIDIA/optix-dev v9.1.0...")
            FetchContent_Declare(
                optix_dev
                GIT_REPOSITORY https://github.com/NVIDIA/optix-dev.git
                GIT_TAG v9.1.0
                GIT_SHALLOW TRUE
            )
            FetchContent_MakeAvailable(optix_dev)
            set(RTS_OPTIX_INCLUDE_DIR "${optix_dev_SOURCE_DIR}/include" CACHE PATH "Path to OptiX headers" FORCE)
        endif()

        if(EXISTS "${RTS_OPTIX_INCLUDE_DIR}/optix.h")
            set(RTS_HAS_OPTIX TRUE)
            set(RTS_OPTIX_IR_DIR "${CMAKE_BINARY_DIR}/optixir")
            set(RTS_OPTIX_IR_FILE "${RTS_OPTIX_IR_DIR}/HardShadow.optixir")
            set(RTS_OPTIX_CACHE_DIR "${CMAKE_BINARY_DIR}/optix_cache")
            file(MAKE_DIRECTORY "${RTS_OPTIX_IR_DIR}")

            set(RTS_NVCC_ARGS
                --optix-ir
                --machine=64
                --use_fast_math
                -std=c++17
                -I "${RTS_OPTIX_INCLUDE_DIR}"
                -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            )
            if(MSVC)
                list(APPEND RTS_NVCC_ARGS -ccbin "${CMAKE_CXX_COMPILER}")
            endif()

            add_custom_command(
                OUTPUT "${RTS_OPTIX_IR_FILE}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${RTS_OPTIX_IR_DIR}"
                COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
                    ${RTS_NVCC_ARGS}
                    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/RayTracing/HardShadow.cu"
                    -o "${RTS_OPTIX_IR_FILE}"
                DEPENDS
                    "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/RayTracing/HardShadow.cu"
                    "${CMAKE_CURRENT_SOURCE_DIR}/include/RayTracingParams.h"
                COMMENT "Compiling OptiX IR shader Shaders/RayTracing/HardShadow.cu"
                VERBATIM
            )

            add_custom_target(RealTimeShadowsOptiXIR DEPENDS "${RTS_OPTIX_IR_FILE}")
            add_dependencies(RealTimeShadows RealTimeShadowsOptiXIR)

            target_include_directories(RealTimeShadows SYSTEM PRIVATE
                "${RTS_OPTIX_INCLUDE_DIR}"
                ${CUDAToolkit_INCLUDE_DIRS}
            )
            target_link_libraries(RealTimeShadows PRIVATE CUDA::cudart)
            target_compile_definitions(RealTimeShadows PRIVATE
                RTS_ENABLE_OPTIX=1
                RTS_OPTIX_IR_DIR="${RTS_OPTIX_IR_DIR}"
                RTS_OPTIX_CACHE_DIR="${RTS_OPTIX_CACHE_DIR}"
            )
            message(STATUS "OptiX ray tracing enabled (headers: ${RTS_OPTIX_INCLUDE_DIR}, nvcc: ${CUDAToolkit_NVCC_EXECUTABLE})")
        else()
            message(WARNING "RTS_ENABLE_OPTIX is ON, but optix.h could not be located. OptiX ray tracing disabled.")
        endif()
    else()
        message(STATUS "CUDA Toolkit not found. OptiX ray tracing reference disabled.")
    endif()
endif()

# Code formatting targets (clang-format)
find_program(RTS_CLANG_FORMAT_EXE
    NAMES clang-format
    HINTS
        "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/Llvm/x64/bin"
        "C:/Program Files/LLVM/bin"
)

if(RTS_CLANG_FORMAT_EXE)
    file(GLOB_RECURSE RTS_FORMAT_FILES
        CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/Shaders/RayTracing/*.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.h"
    )

    add_custom_target(format
        COMMAND "${RTS_CLANG_FORMAT_EXE}" -i --style=file ${RTS_FORMAT_FILES}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Formatting project C++ sources with clang-format"
        VERBATIM
    )

    add_custom_target(format-check
        COMMAND "${RTS_CLANG_FORMAT_EXE}" --dry-run --Werror --style=file ${RTS_FORMAT_FILES}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Checking C++ source formatting with clang-format"
        VERBATIM
    )
else()
    message(STATUS "clang-format not found. Targets 'format' and 'format-check' will not be generated.")
endif()

# Runtime rendering tests
file(GLOB RTS_DEFAULT_TEST_SCENES CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "Configs/*.txt")
list(SORT RTS_DEFAULT_TEST_SCENES)
set(RTS_TEST_SCENE "" CACHE STRING "Optional single scene config override for runtime rendering tests")
set(RTS_TEST_SCENES "" CACHE STRING "Optional semicolon-separated list of scene configs (empty = all Configs/*.txt)")
include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
