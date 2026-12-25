#include <optix.h>
#include "RayTracingParams.h"

extern "C" {
__constant__ RayTracingLaunchParams params;
}

namespace {

__forceinline__ __device__ float3 operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__forceinline__ __device__ float3 operator+(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__forceinline__ __device__ float3 operator*(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__forceinline__ __device__ float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__forceinline__ __device__ unsigned int packRgba8(unsigned int r, unsigned int g, unsigned int b) {
    return (r & 0xFFu) | ((g & 0xFFu) << 8u) | ((b & 0xFFu) << 16u) | 0xFF000000u;
}

__forceinline__ __device__ float3 normalize3(float3 v) {
    const float lenSq = dot3(v, v);
    if (lenSq > 1e-12f) {
        return v * rsqrtf(lenSq);
    }
    return make_float3(0.0f, 0.0f, 0.0f);
}

__forceinline__ __device__ float3 mulMat4Pos(const float m[16], float3 p) {
    return make_float3(m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
                       m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]);
}

__forceinline__ __device__ float3 mulMat3(const float m[9], float3 v) {
    return make_float3(m[0] * v.x + m[3] * v.y + m[6] * v.z, m[1] * v.x + m[4] * v.y + m[7] * v.z,
                       m[2] * v.x + m[5] * v.y + m[8] * v.z);
}

__forceinline__ __device__ unsigned char toByte(float c) {
    const float clamped = fminf(fmaxf(c, 0.0f), 1.0f);
    return static_cast<unsigned char>(clamped * 255.0f + 0.5f);
}

// Direct RGBA8 surface store via inline PTX. The CUDA surf2Dwrite() template takes the address of a stack
// temporary, which the OptiX IR backend lowers to a misaligned local-memory access on sm_120.
__forceinline__ __device__ void writePixel(uint3 idx, unsigned int r, unsigned int g, unsigned int b) {
    const unsigned int packed = packRgba8(r, g, b);
    const int xBytes = static_cast<int>(idx.x * 4u);
    const int y = static_cast<int>(idx.y);
    asm volatile("sust.b.2d.b32.trap [%0, {%1, %2}], {%3};" ::"l"(params.outputSurface), "r"(xBytes), "r"(y),
                 "r"(packed)
                 : "memory");
}

__forceinline__ __device__ void writeSkyPixel(uint3 idx) {
    // Exact byte match for glClearColor(0.63f, 0.82f, 0.96f, 1.0f)
    writePixel(idx, 161u, 209u, 245u);
}

__forceinline__ __device__ float3 evaluateSceneColor(float3 uv, float3 meshColor) {
    if (params.useTextureForColoring != 0u) {
        if (uv.z > 0.99f && uv.z < 1.001f && params.textures[0] != 0) {
            const float4 s = tex2D<float4>(params.textures[0], uv.x, uv.y);
            return make_float3(s.x, s.y, s.z);
        }
        if (uv.z > 1.999f && uv.z < 2.001f && params.textures[1] != 0) {
            const float4 s = tex2D<float4>(params.textures[1], uv.x, uv.y);
            return make_float3(s.x, s.y, s.z);
        }
        if (uv.z > 2.999f && uv.z < 3.001f && params.textures[2] != 0) {
            const float4 s = tex2D<float4>(params.textures[2], uv.x, uv.y);
            return make_float3(s.x, s.y, s.z);
        }
        return meshColor;
    }
    if (params.useMeshColor != 0u) {
        return meshColor;
    }
    return make_float3(0.04f, 0.04f, 0.04f);
}

__forceinline__ __device__ void shadeAndWriteHit(uint3 idx, uint4 tri, float4 p0, float4 p1, float4 p2, float2 bary,
                                                 bool isFrontFace) {
    const float w0 = 1.0f - bary.x - bary.y;
    const float w1 = bary.x;
    const float w2 = bary.y;

    const float4 n0 = params.vertices[tri.x].normalYZUvXY;
    const float4 n1 = params.vertices[tri.y].normalYZUvXY;
    const float4 n2 = params.vertices[tri.z].normalYZUvXY;

    const float3 posObj = make_float3(p0.x * w0 + p1.x * w1 + p2.x * w2, p0.y * w0 + p1.y * w1 + p2.y * w2,
                                      p0.z * w0 + p1.z * w1 + p2.z * w2);
    const float3 normalObj = make_float3(p0.w * w0 + p1.w * w1 + p2.w * w2, n0.x * w0 + n1.x * w1 + n2.x * w2,
                                         n0.y * w0 + n1.y * w1 + n2.y * w2);

    // Inline RT-core shadow ray in object space (defer color/UV loads until after traversal to lower register pressure)
    float3 shadowN = normalize3(normalObj);
    if (!isFrontFace) {
        shadowN = make_float3(-shadowN.x, -shadowN.y, -shadowN.z);
    }

    const float3 toLightObj = params.lightPosObj - posObj;
    const float distSq = dot3(toLightObj, toLightObj);
    float shadow = params.shadowIntensity;
    if (distSq > 1e-10f) {
        const float invDist = rsqrtf(distSq);
        const float dist = distSq * invDist;
        const float3 lightDirObj = toLightObj * invDist;
        if (dot3(shadowN, lightDirObj) > 0.0f) {
            const float3 shadowOrigin = posObj + shadowN * params.rayBias;
            const float tmin = params.rayBias * 0.5f;
            const float tmax = fmaxf(dist - params.rayBias, tmin);
            optixTraverse(params.traversable, shadowOrigin, lightDirObj, tmin, tmax, 0.0f, OptixVisibilityMask(255),
                          OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT |
                              OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
                          0u, 1u, 0u);
            shadow = optixHitObjectIsHit() ? params.shadowIntensity : 1.0f;
        }
    }

    float3 uv = make_float3(0.0f, 0.0f, 0.0f);
    float3 meshColor = make_float3(0.0f, 0.0f, 0.0f);
    if (params.useTextureForColoring != 0u || params.useMeshColor != 0u) {
        const float4 c0 = params.vertices[tri.x].uvZColor;
        const float4 c1 = params.vertices[tri.y].uvZColor;
        const float4 c2 = params.vertices[tri.z].uvZColor;
        uv = make_float3(n0.z * w0 + n1.z * w1 + n2.z * w2, n0.w * w0 + n1.w * w1 + n2.w * w2,
                         c0.x * w0 + c1.x * w1 + c2.x * w2);
        meshColor = make_float3(c0.y * w0 + c1.y * w1 + c2.y * w2, c0.z * w0 + c1.z * w1 + c2.z * w2,
                                c0.w * w0 + c1.w * w1 + c2.w * w2);
    }

    // Exact Phong shading matching Shaders/Common/GBuffer.frag + PhongShading.frag
    const float3 sceneColor = evaluateSceneColor(uv, meshColor);
    const float3 posEye = mulMat4Pos(params.mv, posObj);
    const float3 normalEye = normalize3(mulMat3(params.normalMatrix, normalObj));
    const float3 lightDirEye = normalize3(params.lightPosEye - posEye);
    const float3 viewDirEye = normalize3(make_float3(-posEye.x, -posEye.y, -posEye.z));
    const float nDotL = fmaxf(dot3(normalEye, lightDirEye), 0.0f);
    const float3 reflectDir = normalize3(normalEye * (2.0f * dot3(normalEye, lightDirEye)) - lightDirEye);
    const float rDotE = fmaxf(dot3(reflectDir, viewDirEye), 0.0f);
    const float rDotE3 = rDotE * rDotE * rDotE; // shininess 10.0 * 0.3 = 3.0

    constexpr float kAmbient = 0.4f;
    constexpr float kDiffuse = 0.5f;
    constexpr float kSpecular = 0.25f;

    const float specShadow = shadow - params.shadowIntensity;
    const float lighting = kAmbient + kDiffuse * nDotL + specShadow * kSpecular * rDotE3;
    const float3 shaded = sceneColor * (shadow * lighting);

    writePixel(idx, toByte(shaded.x), toByte(shaded.y), toByte(shaded.z));
}

} // namespace

extern "C" __global__ void __raygen__hard_shadow() {
    const uint3 idx = optixGetLaunchIndex();
    if (idx.x >= params.width || idx.y >= params.height) {
        return;
    }

    const float3 rayUnnorm =
        params.camCorner + params.camDU * static_cast<float>(idx.x) + params.camDV * static_cast<float>(idx.y);
    const float lenSq = dot3(rayUnnorm, rayUnnorm);
    const float invLen = rsqrtf(lenSq);
    const float rayLen = lenSq * invLen;
    const float3 rayDir = rayUnnorm * invLen;

    optixTraverse(params.traversable, params.camOrigin, rayDir, params.zNear * rayLen, params.zFar * rayLen, 0.0f,
                  OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0u, 1u,
                  0u);

    if (!optixHitObjectIsHit()) {
        writeSkyPixel(idx);
        return;
    }

    const unsigned int primIdx = optixHitObjectGetPrimitiveIndex();
    const float2 bary = optixHitObjectGetTriangleBarycentrics();
    const bool isFrontFace = (optixHitObjectGetHitKind() == OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE);

    const uint4 tri = params.indices[primIdx];
    const float4 p0 = params.vertices[tri.x].posNormalX;
    const float4 p1 = params.vertices[tri.y].posNormalX;
    const float4 p2 = params.vertices[tri.z].posNormalX;

    shadeAndWriteHit(idx, tri, p0, p1, p2, bary, isFrontFace);
}

extern "C" __global__ void __raygen__hybrid_shadow() {
    const unsigned int tid = optixGetLaunchIndex().x;
    const unsigned int rawCount = params.hybridIndirectCount[0];
    const unsigned int count = (rawCount < params.maxBoundaryRays) ? rawCount : params.maxBoundaryRays;
    if (tid == 0u && rawCount > params.maxBoundaryRays) {
        params.hybridIndirectCount[0] = params.maxBoundaryRays;
    }

    const unsigned int stride = params.hybridGridSize;
    for (unsigned int i = tid; i < count; i += stride) {
        const float4 ray = params.boundaryRays[i];
        const float3 origin = make_float3(ray.x, ray.y, ray.z);
        const float tmin = ray.w;
        const float3 toLight = params.lightPosObj - origin;
        const float distSq = dot3(toLight, toLight);
        if (distSq <= 1e-10f) {
            params.boundaryLitFlags[i] = 1u;
            continue;
        }
        const float invDist = rsqrtf(distSq);
        const float dist = distSq * invDist;
        const float3 dir = toLight * invDist;
        const float tmax = fmaxf(dist - params.rayBias, tmin);
        optixTraverse(params.traversable, origin, dir, tmin, tmax, 0.0f, OptixVisibilityMask(255),
                      OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT |
                          OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
                      0u, 1u, 0u);
        params.boundaryLitFlags[i] = optixHitObjectIsHit() ? 0u : 1u;
    }
}
