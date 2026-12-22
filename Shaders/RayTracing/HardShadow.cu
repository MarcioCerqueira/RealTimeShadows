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

__forceinline__ __device__ float3 unprojectNdc(const float m[16], float x, float y, float z) {
    const float rx = m[0] * x + m[4] * y + m[8] * z + m[12];
    const float ry = m[1] * x + m[5] * y + m[9] * z + m[13];
    const float rz = m[2] * x + m[6] * y + m[10] * z + m[14];
    const float rw = m[3] * x + m[7] * y + m[11] * z + m[15];
    const float invW = (fabsf(rw) > 1e-12f) ? (1.0f / rw) : 1.0f;
    return make_float3(rx * invW, ry * invW, rz * invW);
}

__forceinline__ __device__ float3 mulMat3(const float m[9], float3 v) {
    return make_float3(m[0] * v.x + m[3] * v.y + m[6] * v.z, m[1] * v.x + m[4] * v.y + m[7] * v.z,
                       m[2] * v.x + m[5] * v.y + m[8] * v.z);
}

__forceinline__ __device__ unsigned char toByte(float c) {
    const float clamped = fminf(fmaxf(c, 0.0f), 1.0f);
    return static_cast<unsigned char>(clamped * 255.0f + 0.5f);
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

} // namespace

extern "C" __global__ void __raygen__hard_shadow() {
    const uint3 idx = optixGetLaunchIndex();
    if (idx.x >= params.width || idx.y >= params.height) {
        return;
    }

    const size_t pixelIndex = static_cast<size_t>(idx.y) * static_cast<size_t>(params.width) + idx.x;

    const float ndcX = ((static_cast<float>(idx.x) + 0.5f) / static_cast<float>(params.width)) * 2.0f - 1.0f;
    const float ndcY = ((static_cast<float>(idx.y) + 0.5f) / static_cast<float>(params.height)) * 2.0f - 1.0f;

    const float3 pNear = unprojectNdc(params.invMvp, ndcX, ndcY, -1.0f);
    const float3 pFar = unprojectNdc(params.invMvp, ndcX, ndcY, 1.0f);
    const float3 rayVec = pFar - pNear;
    const float rayMaxT = sqrtf(dot3(rayVec, rayVec));
    const float3 rayDir = (rayMaxT > 1e-12f) ? (rayVec * (1.0f / rayMaxT)) : make_float3(0.0f, 0.0f, -1.0f);

    optixTraverse(params.traversable, pNear, rayDir, 0.0f, rayMaxT, 0.0f, OptixVisibilityMask(255),
                  OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0u, 1u, 0u);

    if (!optixHitObjectIsHit()) {
        // Exact byte match for glClearColor(0.63f, 0.82f, 0.96f, 1.0f)
        params.outputPixels[pixelIndex] = make_uchar4(161u, 209u, 245u, 255u);
        return;
    }

    const unsigned int primIdx = optixHitObjectGetPrimitiveIndex();
    const float2 bary = optixHitObjectGetTriangleBarycentrics();
    const bool isFrontFace = (optixHitObjectGetHitKind() == OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE);
    const float w0 = 1.0f - bary.x - bary.y;
    const float w1 = bary.x;
    const float w2 = bary.y;

    const uint3 tri = params.indices[primIdx];
    const float3 posObj = params.vertices[tri.x] * w0 + params.vertices[tri.y] * w1 + params.vertices[tri.z] * w2;
    const float3 normalObj =
        (params.normals != nullptr)
            ? (params.normals[tri.x] * w0 + params.normals[tri.y] * w1 + params.normals[tri.z] * w2)
            : make_float3(0.0f, 1.0f, 0.0f);
    const float3 uv = (params.texcoords != nullptr)
                          ? (params.texcoords[tri.x] * w0 + params.texcoords[tri.y] * w1 + params.texcoords[tri.z] * w2)
                          : make_float3(0.0f, 0.0f, 0.0f);
    const float3 meshColor = (params.colors != nullptr)
                                 ? (params.colors[tri.x] * w0 + params.colors[tri.y] * w1 + params.colors[tri.z] * w2)
                                 : make_float3(0.0f, 0.0f, 0.0f);

    // Inline RT-core shadow ray in object space
    float3 shadowN = normalize3(normalObj);
    if (!isFrontFace) {
        shadowN = make_float3(-shadowN.x, -shadowN.y, -shadowN.z);
    }

    const float3 toLightObj = params.lightPosObj - posObj;
    const float distSq = dot3(toLightObj, toLightObj);
    float shadow = params.shadowIntensity;
    if (distSq > 1e-10f) {
        const float dist = sqrtf(distSq);
        const float3 lightDirObj = toLightObj * (1.0f / dist);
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

    // Exact Phong shading matching Shaders/Common/GBuffer.frag + PhongShading.frag
    const float3 sceneColor = evaluateSceneColor(uv, meshColor);
    const float3 posEye = mulMat4Pos(params.mv, posObj);
    const float3 normalEye = normalize3(mulMat3(params.normalMatrix, normalObj));
    const float3 lightDirEye = normalize3(params.lightPosEye - posEye);
    const float3 viewDirEye = normalize3(make_float3(-posEye.x, -posEye.y, -posEye.z));
    const float nDotL = fmaxf(dot3(normalEye, lightDirEye), 0.0f);
    const float3 reflectDir = normalize3(normalEye * (2.0f * dot3(normalEye, lightDirEye)) - lightDirEye);
    const float rDotE = fmaxf(dot3(reflectDir, viewDirEye), 0.0f);

    constexpr float kAmbient = 0.4f;
    constexpr float kDiffuse = 0.5f;
    constexpr float kSpecular = 0.25f;
    constexpr float kShininessExp = 3.0f; // 0.3 * 10.0

    const float specShadow = shadow - params.shadowIntensity;
    const float lighting = kAmbient + kDiffuse * nDotL + specShadow * kSpecular * powf(rDotE, kShininessExp);
    const float3 shaded = sceneColor * (shadow * lighting);

    params.outputPixels[pixelIndex] = make_uchar4(toByte(shaded.x), toByte(shaded.y), toByte(shaded.z), 255u);
}
