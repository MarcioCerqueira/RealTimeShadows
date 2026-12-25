#ifndef RAY_TRACING_PARAMS_H
#define RAY_TRACING_PARAMS_H

#include <cstdint>
#include <cuda_runtime.h>
#include <optix.h>

struct alignas(16) RtVertex {
    float4 posNormalX;   // xyz = object-space position, w = normal.x
    float4 normalYZUvXY; // xy = normal.yz, zw = uv.xy
    float4 uvZColor;     // x = uv.z (texture id), yzw = mesh color rgb
};
static_assert(sizeof(RtVertex) == 48, "RtVertex must be 48 bytes (3 x float4)");
static_assert(alignof(RtVertex) == 16, "RtVertex must be 16-byte aligned");

struct RayTracingLaunchParams {
    OptixTraversableHandle traversable;
    cudaSurfaceObject_t outputSurface;
    std::uint32_t *hybridIndirectCount;
    const float4 *boundaryRays;
    std::uint32_t *boundaryLitFlags;
    const RtVertex *vertices;
    const uint4 *indices;
    cudaTextureObject_t textures[3];
    float mv[16];
    float normalMatrix[9];
    float3 camOrigin;
    float3 camCorner;
    float3 camDU;
    float3 camDV;
    float3 lightPosObj;
    float3 lightPosEye;
    float zNear;
    float zFar;
    float shadowIntensity;
    float rayBias;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t maxBoundaryRays;
    std::uint32_t hybridGridSize;
    std::uint32_t useTextureForColoring;
    std::uint32_t useMeshColor;
    std::uint32_t numTextures;
};

#endif
