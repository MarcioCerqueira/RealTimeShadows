#ifndef RAY_TRACING_PARAMS_H
#define RAY_TRACING_PARAMS_H

#include <cstdint>
#include <cuda_runtime.h>
#include <optix.h>

struct RayTracingLaunchParams {
    OptixTraversableHandle traversable;
    uchar4 *outputPixels;
    const float3 *vertices;
    const float3 *normals;
    const float3 *texcoords;
    const float3 *colors;
    const uint3 *indices;
    cudaTextureObject_t textures[3];
    float invMvp[16];
    float mv[16];
    float normalMatrix[9];
    float3 lightPosObj;
    float3 lightPosEye;
    float shadowIntensity;
    float rayBias;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t useTextureForColoring;
    std::uint32_t useMeshColor;
    std::uint32_t numTextures;
};

#endif
