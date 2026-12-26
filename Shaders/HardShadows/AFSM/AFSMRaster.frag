#version 450 core

layout(early_fragment_tests) in;

in TriOut {
    flat uint triIdx;
}
fsIn;

layout(std430, binding = 1) coherent buffer VisibilityBits {
    uint visibilityBits[];
};

layout(std430, binding = 2) readonly buffer CellCount {
    uint cellCount[];
};

layout(std430, binding = 3) readonly buffer CellOffset {
    uint cellOffset[];
};

layout(std430, binding = 6) readonly buffer SamplesBuf {
    vec4 samples[];
};

struct PreparedTri {
    vec4 v0;
    vec4 v1;
    vec4 v2;
    vec4 e0;
    vec4 e1;
    vec4 e2;
};

layout(std430, binding = 9) readonly buffer PreparedTris {
    PreparedTri preparedTris[];
};

uniform int gridSize;
uniform uint maxSamples;
uniform float rayBiasSq;
uniform vec3 lightPosObj;

void main() {
    int ix = clamp(int(gl_FragCoord.x), 0, gridSize - 1);
    int iy = clamp(int(gl_FragCoord.y), 0, gridSize - 1);
    uint cellIdx = uint(iy) * uint(gridSize) + uint(ix);

    uint count = cellCount[cellIdx];
    if (count == 0u) {
        return;
    }

    uint offset = cellOffset[cellIdx];
    uint end = min(offset + count, maxSamples);

    PreparedTri tri = preparedTris[fsIn.triIdx];
    vec3 triV0 = tri.e0.xyz;
    vec3 triE1 = tri.e1.xyz;
    vec3 triE2 = tri.e2.xyz;

    for (uint i = offset; i < end; ++i) {
        vec4 s = samples[i];
        vec3 orig = s.xyz;
        vec3 dir = lightPosObj - orig;
        vec3 pvec = cross(dir, triE2);
        float det = dot(triE1, pvec);
        if (abs(det) > 1e-12) {
            float invDet = 1.0 / det;
            vec3 tvec = orig - triV0;
            float u = dot(tvec, pvec) * invDet;
            const float kBaryEps = 1e-6;
            if (u >= -kBaryEps && u <= 1.0 + kBaryEps) {
                vec3 qvec = cross(tvec, triE1);
                float v = dot(dir, qvec) * invDet;
                if (v >= -kBaryEps && (u + v) <= 1.0 + kBaryEps) {
                    float t = dot(triE2, qvec) * invDet;
                    if (t > 0.0 && t < 1.0) {
                        float distSq = dot(dir, dir);
                        if (t * t * distSq > 0.25 * rayBiasSq && (1.0 - t) * (1.0 - t) * distSq > rayBiasSq) {
                            uint pixelIdx = floatBitsToUint(s.w);
                            uint wordIdx = pixelIdx >> 5u;
                            uint bitMask = 1u << (pixelIdx & 31u);
                            if ((visibilityBits[wordIdx] & bitMask) != 0u) {
                                atomicAnd(visibilityBits[wordIdx], ~bitMask);
                            }
                        }
                    }
                }
            }
        }
    }
}
