#version 450 core

layout(depth_greater) out float gl_FragDepth;

layout(std430, binding = 0) readonly buffer SPSMParams {
    uint minTanXBits;
    uint maxTanXBits;
    uint minTanYBits;
    uint maxTanYBits;
    uint maxRecvEyeZBits;
    uint validSampleCount;
    uint pad0;
    uint pad1;
    uint drawCount;
    uint drawInstanceCount;
    uint drawFirst;
    uint drawBaseInstance;
    mat4 lightProj;
    mat4 lightMVP;
    float lightNear;
    float lightFar;
    float pad2;
    float pad3;
}
spsm;

layout(std430, binding = 1) readonly buffer ScenePositions {
    vec4 positions[];
};

layout(std430, binding = 2) readonly buffer SceneIndices {
    uvec4 indices[];
};

uniform usampler2D spsmStdTriIdTex;
uniform uint numTriangles;

layout(location = 0) out uint outTriId;

void main() {
    uint tid = uint(gl_PrimitiveID);
    uint triId1 = tid + 1u;

    // 2-layer conservative depth peeling: skip the triangle already stored in Pass A.
    if (triId1 == texelFetch(spsmStdTriIdTex, ivec2(gl_FragCoord.xy), 0).r) {
        discard;
    }

    float zMin = 0.0;
    if (tid < numTriangles) {
        uvec4 tri = indices[tid];
        if (tri.w != 0u) {
            mat4 M = spsm.lightMVP;
            vec4 row2 = vec4(M[0][2], M[1][2], M[2][2], M[3][2]);
            vec4 row3 = vec4(M[0][3], M[1][3], M[2][3], M[3][3]);

            vec4 v0 = vec4(positions[tri.x].xyz, 1.0);
            vec4 v1 = vec4(positions[tri.y].xyz, 1.0);
            vec4 v2 = vec4(positions[tri.z].xyz, 1.0);

            float w0 = dot(row3, v0);
            float w1 = dot(row3, v1);
            float w2 = dot(row3, v2);

            if (w0 > 1e-6 && w1 > 1e-6 && w2 > 1e-6) {
                float z0 = clamp((dot(row2, v0) / w0) * 0.5 + 0.5, 0.0, 1.0);
                float z1 = clamp((dot(row2, v1) / w1) * 0.5 + 0.5, 0.0, 1.0);
                float z2 = clamp((dot(row2, v2) / w2) * 0.5 + 0.5, 0.0, 1.0);
                zMin = min(z0, min(z1, z2));
            }
        }
    }

    gl_FragDepth = max(gl_FragCoord.z, zMin);
    outTriId = triId1;
}
