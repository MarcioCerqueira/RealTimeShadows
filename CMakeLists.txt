cmake_minimum_required(VERSION 3.20)

if(POLICY CMP0072)
    cmake_policy(SET CMP0072 NEW)
endif()

project(RealTimeShadows LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(RTS_ENABLE_CUDA "Enable CUDA-accelerated EDT shadow techniques (EDTSM, EDTSSM, SSEDTSSM) when nvcc is available" ON)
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

# Detect CUDA Toolkit optionally so RealTimeShadows can still build without nvcc
set(RTS_HAS_CUDA OFF)
if(RTS_ENABLE_CUDA)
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
            "CUDA compiler (nvcc) not found. EDTSM, EDTSSM, and SSEDTSSM techniques will be disabled "
            "in RealTimeShadows. Install the NVIDIA CUDA Toolkit to enable them.")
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
    CXX_STANDARD 23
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

# Shared CUDA Euclidean Distance Transform library (used by EDTSM, EDTSSM, SSEDTSSM)
if(RTS_HAS_CUDA)
    add_library(RealTimeShadowsEDT STATIC
        src/EDT/pba2DHost.cu
    )
    # Keep CUDA on C++20 for CUDA Toolkit 12+ and CMake 3.20-3.31 compatibility
    # (CMake 3.31 caps CMAKE_CUDA_STANDARD_LATEST at 20 for NVIDIA nvcc).
    set_target_properties(RealTimeShadowsEDT PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
    )
    target_include_directories(RealTimeShadowsEDT PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
    target_link_libraries(RealTimeShadowsEDT PUBLIC
        CUDA::cudart
    )
endif()

# Unified RealTimeShadows application (Shadow Volumes + Hard Shadow Mapping + Soft Shadow Mapping)
add_executable(RealTimeShadows
    src/Apps/Main.cpp
    src/Apps/AppContext.cpp
    src/Apps/ShadowVolumesRenderer.cpp
    src/Apps/HardShadowRenderer.cpp
    src/Apps/SoftShadowRenderer.cpp
    src/ShadowVolume.cpp
)

set_target_properties(RealTimeShadows PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)
rts_configure_static_analysis(RealTimeShadows)
target_link_libraries(RealTimeShadows PRIVATE RealTimeShadowsCommon)

if(RTS_HAS_CUDA)
    target_link_libraries(RealTimeShadows PRIVATE RealTimeShadowsEDT)
    target_compile_definitions(RealTimeShadows PRIVATE RTS_HAS_CUDA)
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
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.h"
    )
    list(FILTER RTS_FORMAT_FILES EXCLUDE REGEX "include/glm/")

    add_custom_target(format
        COMMAND "${RTS_CLANG_FORMAT_EXE}" -i --style=file ${RTS_FORMAT_FILES}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Formatting project C++/CUDA sources with clang-format"
        VERBATIM
    )

    add_custom_target(format-check
        COMMAND "${RTS_CLANG_FORMAT_EXE}" --dry-run --Werror --style=file ${RTS_FORMAT_FILES}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Checking C++/CUDA source formatting with clang-format"
        VERBATIM
    )
else()
    message(STATUS "clang-format not found. Targets 'format' and 'format-check' will not be generated.")
endif()

# Runtime rendering smoke tests
set(RTS_TEST_SCENE "Configs/Door.txt" CACHE STRING "Scene config used by runtime rendering smoke tests")
include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
