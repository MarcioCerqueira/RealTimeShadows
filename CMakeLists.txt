cmake_minimum_required(VERSION 3.18)

if(POLICY CMP0072)
    cmake_policy(SET CMP0072 NEW)
endif()

project(RealTimeShadows LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BUILD_SHADOW_VOLUMES "Build the ShadowVolumes application (no CUDA required)" ON)
option(BUILD_SHADOW_MAPPING "Build the ShadowMapping application (requires CUDA Toolkit)" ON)
option(BUILD_SOFT_SHADOW_MAPPING "Build the SoftShadowMapping application (requires CUDA Toolkit)" ON)
option(RTS_ENABLE_CLANG_TIDY "Enable clang-tidy static analysis during C++ builds" OFF)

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

# Detect CUDA Toolkit optionally so ShadowVolumes can still build without nvcc
set(RTS_HAS_CUDA OFF)
if(BUILD_SHADOW_MAPPING OR BUILD_SOFT_SHADOW_MAPPING)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.23")
                set(CMAKE_CUDA_ARCHITECTURES "all-major")
            else()
                set(CMAKE_CUDA_ARCHITECTURES "75;86")
            endif()
        endif()
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(RTS_HAS_CUDA ON)
    else()
        message(WARNING
            "CUDA compiler (nvcc) not found. Skipping ShadowMapping and SoftShadowMapping targets. "
            "Install the NVIDIA CUDA Toolkit to build them.")
    endif()
endif()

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

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

# Shared C++/OpenGL library
add_library(RealTimeShadowsCommon STATIC
    src/Filter.cpp
    src/Image.cpp
    src/Apps/AppUtils.cpp
    src/IO/OBJLoader.cpp
    src/IO/SceneLoader.cpp
    src/Scene/Mesh.cpp
    src/Scene/LightSource/LightSource.cpp
    src/Scene/LightSource/QuadTreeLightSource.cpp
    src/Scene/LightSource/UniformSampledLightSource.cpp
    src/Viewers/MyGLGeometryViewer.cpp
    src/Viewers/MyGLTextureViewer.cpp
    src/Viewers/shader.cpp
)

set_target_properties(RealTimeShadowsCommon PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
rts_configure_static_analysis(RealTimeShadowsCommon)

target_include_directories(RealTimeShadowsCommon PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    ${OpenCV_INCLUDE_DIRS}
)

target_compile_definitions(RealTimeShadowsCommon PUBLIC
    $<$<COMPILE_LANGUAGE:CXX>:RTS_SHADER_BASE_DIR="${CMAKE_CURRENT_SOURCE_DIR}">
    $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE NOMINMAX>
    $<$<PLATFORM_ID:Darwin>:GL_SILENCE_DEPRECATION>
)

target_link_libraries(RealTimeShadowsCommon PUBLIC
    OpenGL::GL
    $<$<TARGET_EXISTS:OpenGL::GLU>:OpenGL::GLU>
    GLEW::GLEW
    ${RTS_GLUT_TARGET}
    ${OpenCV_LIBS}
)

# Shared CUDA Euclidean Distance Transform library (used by ShadowMapping and SoftShadowMapping)
if(RTS_HAS_CUDA)
    add_library(RealTimeShadowsEDT STATIC
        src/EDT/pba2DHost.cu
    )
    set_target_properties(RealTimeShadowsEDT PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    target_include_directories(RealTimeShadowsEDT PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
    target_link_libraries(RealTimeShadowsEDT PUBLIC
        CUDA::cudart
    )
endif()

# ShadowVolumes (CPU/OpenGL only)
if(BUILD_SHADOW_VOLUMES)
    add_executable(ShadowVolumes
        src/Apps/ShadowVolumesMain.cpp
        src/ShadowVolume.cpp
    )
    set_target_properties(ShadowVolumes PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    rts_configure_static_analysis(ShadowVolumes)
    target_link_libraries(ShadowVolumes PRIVATE RealTimeShadowsCommon)
endif()

# ShadowMapping (OpenGL + CUDA EDT)
if(BUILD_SHADOW_MAPPING AND RTS_HAS_CUDA)
    add_executable(ShadowMapping
        src/Apps/ShadowMappingMain.cpp
    )
    set_target_properties(ShadowMapping PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    rts_configure_static_analysis(ShadowMapping)
    target_link_libraries(ShadowMapping PRIVATE
        RealTimeShadowsCommon
        RealTimeShadowsEDT
    )
endif()

# SoftShadowMapping (OpenGL + CUDA EDT)
if(BUILD_SOFT_SHADOW_MAPPING AND RTS_HAS_CUDA)
    add_executable(SoftShadowMapping
        src/Apps/SoftShadowMappingMain.cpp
    )
    set_target_properties(SoftShadowMapping PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    rts_configure_static_analysis(SoftShadowMapping)
    target_link_libraries(SoftShadowMapping PRIVATE
        RealTimeShadowsCommon
        RealTimeShadowsEDT
    )
endif()

# Runtime rendering smoke tests
set(RTS_TEST_SCENE "Configs/Door.txt" CACHE STRING "Scene config used by runtime rendering smoke tests")
include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
