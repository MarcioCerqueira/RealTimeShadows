cmake_minimum_required(VERSION 3.18)

if(POLICY CMP0072)
    cmake_policy(SET CMP0072 NEW)
endif()

project(RealTimeShadows LANGUAGES CXX)

option(BUILD_SHADOW_VOLUMES "Build the ShadowVolumes application (no CUDA required)" ON)
option(BUILD_SHADOW_MAPPING "Build the ShadowMapping application (requires CUDA Toolkit)" ON)
option(BUILD_SOFT_SHADOW_MAPPING "Build the SoftShadowMapping application (requires CUDA Toolkit)" ON)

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

function(rts_configure_common target subdir)
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )

    target_include_directories(${target} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/${subdir}/include"
        ${OpenCV_INCLUDE_DIRS}
    )

    target_compile_definitions(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:RTS_APP_SUBDIR="${subdir}">
        $<$<COMPILE_LANGUAGE:CXX>:RTS_SHADER_BASE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/${subdir}">
        $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE NOMINMAX>
        $<$<PLATFORM_ID:Darwin>:GL_SILENCE_DEPRECATION>
    )

    target_link_libraries(${target} PRIVATE
        OpenGL::GL
        $<$<TARGET_EXISTS:OpenGL::GLU>:OpenGL::GLU>
        GLEW::GLEW
        ${RTS_GLUT_TARGET}
        ${OpenCV_LIBS}
    )
endfunction()

# ShadowVolumes (CPU/OpenGL only; excludes duplicate ShadowVolumes/src/Viewers/OBJLoader.cpp)
if(BUILD_SHADOW_VOLUMES)
    add_executable(ShadowVolumes
        ShadowVolumes/src/Image.cpp
        ShadowVolumes/src/main.cpp
        ShadowVolumes/src/Mesh.cpp
        ShadowVolumes/src/ShadowVolume.cpp
        ShadowVolumes/src/IO/OBJLoader.cpp
        ShadowVolumes/src/IO/SceneLoader.cpp
        ShadowVolumes/src/Viewers/MyGLGeometryViewer.cpp
        ShadowVolumes/src/Viewers/MyGLTextureViewer.cpp
        ShadowVolumes/src/Viewers/shader.cpp
    )
    rts_configure_common(ShadowVolumes "ShadowVolumes")
endif()

# ShadowMapping (OpenGL + CUDA EDT)
if(BUILD_SHADOW_MAPPING AND RTS_HAS_CUDA)
    add_executable(ShadowMapping
        ShadowMapping/src/Filter.cpp
        ShadowMapping/src/Image.cpp
        ShadowMapping/src/main.cpp
        ShadowMapping/src/Mesh.cpp
        ShadowMapping/src/EDT/pba2DHost.cu
        ShadowMapping/src/IO/OBJLoader.cpp
        ShadowMapping/src/IO/SceneLoader.cpp
        ShadowMapping/src/Viewers/MyGLGeometryViewer.cpp
        ShadowMapping/src/Viewers/MyGLTextureViewer.cpp
        ShadowMapping/src/Viewers/shader.cpp
    )
    rts_configure_common(ShadowMapping "ShadowMapping")
    set_target_properties(ShadowMapping PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    target_link_libraries(ShadowMapping PRIVATE CUDA::cudart)
endif()

# SoftShadowMapping (OpenGL + CUDA EDT)
if(BUILD_SOFT_SHADOW_MAPPING AND RTS_HAS_CUDA)
    add_executable(SoftShadowMapping
        SoftShadowMapping/src/Filter.cpp
        SoftShadowMapping/src/Image.cpp
        SoftShadowMapping/src/main.cpp
        SoftShadowMapping/src/EDT/pba2DHost.cu
        SoftShadowMapping/src/IO/OBJLoader.cpp
        SoftShadowMapping/src/IO/SceneLoader.cpp
        SoftShadowMapping/src/Scene/Mesh.cpp
        SoftShadowMapping/src/Scene/LightSource/LightSource.cpp
        SoftShadowMapping/src/Scene/LightSource/QuadTreeLightSource.cpp
        SoftShadowMapping/src/Scene/LightSource/UniformSampledLightSource.cpp
        SoftShadowMapping/src/Viewers/MyGLGeometryViewer.cpp
        SoftShadowMapping/src/Viewers/MyGLTextureViewer.cpp
        SoftShadowMapping/src/Viewers/shader.cpp
    )
    rts_configure_common(SoftShadowMapping "SoftShadowMapping")
    set_target_properties(SoftShadowMapping PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    target_link_libraries(SoftShadowMapping PRIVATE CUDA::cudart)
endif()

# Runtime rendering smoke tests
set(RTS_TEST_SCENE "Configs/Door.txt" CACHE STRING "Scene config used by runtime rendering smoke tests")
include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
