#version 450 core

flat in ivec2 vPx;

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

uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform sampler2D colorMap;
uniform usampler2D spsmStdTriIdTex;
uniform sampler2D spsmStdDepthTex;
uniform usampler2D spsmConsTriIdTex;
uniform sampler2D spsmConsDepthTex;

uniform mat4 MV;
uniform mat4 lightViewModel;
uniform mat3 normalMatrix;
uniform vec3 lightPosition;
uniform vec3 lightPosObj;
uniform float shadowIntensity;
uniform float rayBias;
uniform float rayBiasSq;
uniform int spsmSize;
uniform uint numTriangles;

layout(location = 0) out vec4 fragColor;

int testTriangleRay(uint triId1Based, vec3 orig, vec3 dir, float distSq) {
    if (triId1Based == 0u || triId1Based > numTriangles) {
        return 0;
    }

    uvec4 tri = indices[triId1Based - 1u];
    if (tri.w == 0u) {
        return 0;
    }

    vec3 v0 = positions[tri.x].xyz;
    vec3 v1 = positions[tri.y].xyz;
    vec3 v2 = positions[tri.z].xyz;

    vec3 e1 = v1 - v0;
    vec3 e2 = v2 - v0;
    vec3 pvec = cross(dir, e2);
    float det = dot(e1, pvec);
    if (abs(det) <= 1e-12) {
        return 0;
    }

    const float kBaryEps = 1e-5;
    float invDet = 1.0 / det;
    vec3 tvec = orig - v0;
    float u = dot(tvec, pvec) * invDet;
    if (u < -kBaryEps || u > 1.0 + kBaryEps) {
        return 0;
    }

    vec3 qvec = cross(tvec, e1);
    float v = dot(dir, qvec) * invDet;
    if (v < -kBaryEps || (u + v) > 1.0 + kBaryEps) {
        return 0;
    }

    float t = dot(e2, qvec) * invDet;
    if (t > 0.0 && t < 1.0 && (t * t * distSq > 0.25 * rayBiasSq) && ((1.0 - t) * (1.0 - t) * distSq > rayBiasSq)) {
        return 1;
    }

    return 2;
}

float linearizeLightDepth(float d) {
    float ndcZ = d * 2.0 - 1.0;
    return spsm.lightProj[3][2] / (ndcZ + spsm.lightProj[2][2]);
}

void addCandidate(inout uint cand[18], inout uint candCells[18], inout int candCount, uint id, uint cellBit) {
    if (id == 0u) {
        return;
    }
    for (int i = 0; i < candCount; ++i) {
        if (cand[i] == id) {
            candCells[i] |= cellBit;
            return;
        }
    }
    if (candCount < 18) {
        cand[candCount] = id;
        candCells[candCount] = cellBit;
        candCount++;
    }
}

float occBit(uint mask, int idx) {
    return ((mask & (1u << uint(idx))) != 0u) ? 1.0 : 0.0;
}

bool evaluateBoundary(vec2 uv, vec3 sampleOrigin, vec3 toLight, float distSq, float sRecv, float slopeMargin,
                      float texelWorld) {
    ivec2 center = clamp(ivec2(floor(uv * float(spsmSize))), ivec2(0), ivec2(spsmSize - 1));
    float thresh = sRecv - slopeMargin;

    uint cand[18];
    uint candCells[18];
    int candCount = 0;

    // Stage 2: collect unique 3x3 IDs ONLY (defer depth fetches until after ray tests miss).
    for (int dy = -1; dy <= 1; ++dy) {
        int ty = clamp(center.y + dy, 0, spsmSize - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int tx = clamp(center.x + dx, 0, spsmSize - 1);
            int idx = (dy + 1) * 3 + (dx + 1);
            uint cellBit = 1u << uint(idx);
            ivec2 tc = ivec2(tx, ty);

            addCandidate(cand, candCells, candCount, texelFetch(spsmStdTriIdTex, tc, 0).r, cellBit);
            addCandidate(cand, candCells, candCount, texelFetch(spsmConsTriIdTex, tc, 0).r, cellBit);
        }
    }

    bool anyConsistent = false;
    for (int i = 0; i < candCount; ++i) {
        int res = testTriangleRay(cand[i], sampleOrigin, toLight, distSq);
        if (res == 1) {
            return false;
        }
        if (res == 2) {
            anyConsistent = true;
        }
    }

    // Stage 3: analytical shadow-edge reconstruction using compact 9-bit occlusion mask.
    uint occMask = 0u;
    for (int dy = -1; dy <= 1; ++dy) {
        int ty = clamp(center.y + dy, 0, spsmSize - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int tx = clamp(center.x + dx, 0, spsmSize - 1);
            int idx = (dy + 1) * 3 + (dx + 1);
            ivec2 tc = ivec2(tx, ty);

            uint idS = texelFetch(spsmStdTriIdTex, tc, 0).r;
            uint idC = texelFetch(spsmConsTriIdTex, tc, 0).r;
            if (idS == 0u && idC == 0u) {
                continue;
            }

            float sBest = 1e30;
            if (idS != 0u) {
                sBest = min(sBest, linearizeLightDepth(texelFetch(spsmStdDepthTex, tc, 0).r));
            }
            if (idC != 0u) {
                sBest = min(sBest, linearizeLightDepth(texelFetch(spsmConsDepthTex, tc, 0).r));
            }
            if (sBest < thresh) {
                occMask |= (1u << uint(idx));
            }
        }
    }

    if (occMask == 0u) {
        return true;
    }

    // Isolated-neighbor discard (Figure 1 top-right) directly on 9-bit mask.
    uint keepMask = 0x1FFu;
    uint b0 = occMask & 1u;
    uint b1 = (occMask >> 1u) & 1u;
    uint b2 = (occMask >> 2u) & 1u;
    uint b3 = (occMask >> 3u) & 1u;
    uint b5 = (occMask >> 5u) & 1u;
    uint b6 = (occMask >> 6u) & 1u;
    uint b7 = (occMask >> 7u) & 1u;
    uint b8 = (occMask >> 8u) & 1u;

    if (b0 != b1 && b0 != b3) {
        keepMask &= ~(1u << 0u);
    }
    if (b2 != b1 && b2 != b5) {
        keepMask &= ~(1u << 2u);
    }
    if (b6 != b3 && b6 != b7) {
        keepMask &= ~(1u << 6u);
    }
    if (b8 != b5 && b8 != b7) {
        keepMask &= ~(1u << 8u);
    }

    uint cleanOcc = occMask & keepMask;

    float gx = (occBit(cleanOcc, 2) + 2.0 * occBit(cleanOcc, 5) + occBit(cleanOcc, 8)) -
               (occBit(cleanOcc, 0) + 2.0 * occBit(cleanOcc, 3) + occBit(cleanOcc, 6));
    float gy = (occBit(cleanOcc, 6) + 2.0 * occBit(cleanOcc, 7) + occBit(cleanOcc, 8)) -
               (occBit(cleanOcc, 0) + 2.0 * occBit(cleanOcc, 1) + occBit(cleanOcc, 2));
    vec2 g = vec2(gx, gy);

    bool edgeReconstructed = false;
    if (dot(g, g) >= 1e-4) {
        vec2 dHat = normalize(g);
        vec2 tHat = vec2(-dHat.y, dHat.x);
        vec2 p2d = uv * float(spsmSize);

        const int kMaxEdges = 24;
        const int kMaxVerts = 24;
        vec4 edges[kMaxEdges];
        int edgeCount = 0;
        vec3 candVerts[kMaxVerts];
        int vertCount = 0;

        float minOccluderGap = max(slopeMargin, 0.5 * rayBias);

        for (int k = 0; k < candCount; ++k) {
            if ((candCells[k] & cleanOcc) == 0u) {
                continue;
            }
            uint triId = cand[k];
            if (triId == 0u || triId > numTriangles) {
                continue;
            }
            uvec4 tri = indices[triId - 1u];
            if (tri.w == 0u) {
                continue;
            }

            vec3 v0 = positions[tri.x].xyz;
            vec3 v1 = positions[tri.y].xyz;
            vec3 v2 = positions[tri.z].xyz;

            vec4 c0 = spsm.lightMVP * vec4(v0, 1.0);
            vec4 c1 = spsm.lightMVP * vec4(v1, 1.0);
            vec4 c2 = spsm.lightMVP * vec4(v2, 1.0);
            if (c0.w <= 1e-6 || c1.w <= 1e-6 || c2.w <= 1e-6) {
                continue;
            }

            float ez0 = -(lightViewModel * vec4(v0, 1.0)).z;
            float ez1 = -(lightViewModel * vec4(v1, 1.0)).z;
            float ez2 = -(lightViewModel * vec4(v2, 1.0)).z;
            if (min(ez0, min(ez1, ez2)) >= sRecv - minOccluderGap) {
                continue;
            }

            vec2 q0 = (c0.xy / c0.w * 0.5 + 0.5) * float(spsmSize);
            vec2 q1 = (c1.xy / c1.w * 0.5 + 0.5) * float(spsmSize);
            vec2 q2 = (c2.xy / c2.w * 0.5 + 0.5) * float(spsmSize);

            vec2 lp[3];
            lp[0] = vec2(dot(q0 - p2d, tHat), dot(q0 - p2d, dHat));
            lp[1] = vec2(dot(q1 - p2d, tHat), dot(q1 - p2d, dHat));
            lp[2] = vec2(dot(q2 - p2d, tHat), dot(q2 - p2d, dHat));
            float ez[3] = float[3](ez0, ez1, ez2);

            for (int e = 0; e < 3 && edgeCount < kMaxEdges; ++e) {
                edges[edgeCount++] = vec4(lp[e], lp[(e + 1) % 3]);
            }

            for (int v = 0; v < 3 && vertCount < kMaxVerts; ++v) {
                vec2 cur = lp[v];
                if (ez[v] >= sRecv - 0.5 * rayBias) {
                    continue;
                }
                if (abs(cur.x) > 3.5 || abs(cur.y) > 3.5) {
                    continue;
                }
                vec2 dNext = lp[(v + 1) % 3] - cur;
                vec2 dPrev = lp[(v + 2) % 3] - cur;
                float lNext = length(dNext);
                float lPrev = length(dPrev);
                if (lNext <= 1e-5 || lPrev <= 1e-5) {
                    continue;
                }
                vec2 bisector = dNext / lNext + dPrev / lPrev;
                if (dot(bisector, bisector) > 1e-8 && bisector.y > 0.0) {
                    candVerts[vertCount++] = vec3(cur.x, cur.y, ez[v]);
                }
            }
        }

        // Edge-occlusion discard (Figure 2) and nearest left/right surviving vertex search.
        bool hasLeft = false;
        bool hasRight = false;
        vec3 leftV = vec3(-1e30, 0.0, 0.0);
        vec3 rightV = vec3(1e30, 0.0, 0.0);

        for (int i = 0; i < vertCount; ++i) {
            vec3 cv = candVerts[i];
            bool occludedByEdge = false;
            for (int e = 0; e < edgeCount; ++e) {
                vec4 seg = edges[e];
                float uMin = min(seg.x, seg.z);
                float uMax = max(seg.x, seg.z);
                if (uMin + 1e-4 < cv.x && cv.x < uMax - 1e-4) {
                    float t = (cv.x - seg.x) / (seg.z - seg.x);
                    float dEdge = mix(seg.y, seg.w, t);
                    if (dEdge < cv.y - 1e-4) {
                        occludedByEdge = true;
                        break;
                    }
                }
            }
            if (occludedByEdge) {
                continue;
            }

            if (cv.x <= 0.0 && (!hasLeft || cv.x > leftV.x)) {
                hasLeft = true;
                leftV = cv;
            }
            if (cv.x >= 0.0 && (!hasRight || cv.x < rightV.x)) {
                hasRight = true;
                rightV = cv;
            }
        }

        if (hasLeft && hasRight) {
            float spanU = rightV.x - leftV.x;
            float maxDepthDiff = max(4.0 * texelWorld, 0.05 * sRecv);
            if (spanU <= 3.5 && abs(leftV.z - rightV.z) <= maxDepthDiff) {
                edgeReconstructed = true;
                float dAtP = (spanU < 1e-5) ? min(leftV.y, rightV.y) : (rightV.x * leftV.y - leftV.x * rightV.y) / spanU;
                if (dAtP <= 0.0) {
                    return false;
                }
            }
        }
    }

    // No-holes depth fallback when Stage 3 cannot span a valid edge (matches RGSM's fallback).
    if (!edgeReconstructed && !anyConsistent) {
        vec2 texPos = uv * float(spsmSize) - 0.5;
        ivec2 base = ivec2(floor(texPos));
        vec2 frac = clamp(texPos - vec2(base), vec2(0.0), vec2(1.0));
        ivec2 c00 = clamp(base, ivec2(0), ivec2(spsmSize - 1));
        ivec2 c10 = clamp(base + ivec2(1, 0), ivec2(0), ivec2(spsmSize - 1));
        ivec2 c01 = clamp(base + ivec2(0, 1), ivec2(0), ivec2(spsmSize - 1));
        ivec2 c11 = clamp(base + ivec2(1, 1), ivec2(0), ivec2(spsmSize - 1));

        uint t00 = texelFetch(spsmStdTriIdTex, c00, 0).r;
        uint t10 = texelFetch(spsmStdTriIdTex, c10, 0).r;
        uint t01 = texelFetch(spsmStdTriIdTex, c01, 0).r;
        uint t11 = texelFetch(spsmStdTriIdTex, c11, 0).r;
        if (min(min(t00, t10), min(t01, t11)) != 0u) {
            float s00 = linearizeLightDepth(texelFetch(spsmStdDepthTex, c00, 0).r);
            float s10 = linearizeLightDepth(texelFetch(spsmStdDepthTex, c10, 0).r);
            float s01 = linearizeLightDepth(texelFetch(spsmStdDepthTex, c01, 0).r);
            float s11 = linearizeLightDepth(texelFetch(spsmStdDepthTex, c11, 0).r);
            if (max(max(s00, s10), max(s01, s11)) < thresh) {
                float sInterp = mix(mix(s00, s10, frac.x), mix(s01, s11, frac.x), frac.y);
                if (sInterp < thresh) {
                    return false;
                }
            }
        }
    }

    return true;
}

void main() {
    ivec2 px = vPx;
    vec4 vertex = texelFetch(vertexMap, px, 0);
    vec4 normData = texelFetch(normalMap, px, 0);

    vec3 shadowN = normalize(normData.xyz);
    if (normData.w < 0.5) {
        shadowN = -shadowN;
    }

    vec3 toLight = lightPosObj - vertex.xyz;
    float distSq = dot(toLight, toLight);
    vec3 sampleOrigin = vertex.xyz + shadowN * rayBias;
    vec4 clip = spsm.lightMVP * vec4(sampleOrigin, 1.0);
    vec2 uv = (clip.xy / clip.w) * 0.5 + 0.5;

    vec3 pLV = (lightViewModel * vec4(sampleOrigin, 1.0)).xyz;
    float sRecv = -pLV.z;
    vec3 nLV = normalize(mat3(lightViewModel) * shadowN);
    vec3 viewDir = normalize(pLV);
    float cosTheta = max(abs(dot(nLV, viewDir)), 0.05);
    float tanTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta)) / cosTheta;
    float halfW = 1.0 / max(abs(spsm.lightProj[0][0]), 1e-6);
    float halfH = 1.0 / max(abs(spsm.lightProj[1][1]), 1e-6);
    float texelWorld = sRecv * 2.0 * max(halfW, halfH) / float(spsmSize);
    float slopeMargin = min(texelWorld * (1.5 * tanTheta + 1.0), 0.05 * sRecv) + 4.0 * rayBias;

    bool lit = evaluateBoundary(uv, sampleOrigin, toLight, distSq, sRecv, slopeMargin, texelWorld);
    float shadow = lit ? 1.0 : shadowIntensity;

    vec4 fragmentColor = texelFetch(colorMap, px, 0);
    vec3 posEye = (MV * vertex).xyz;
    vec3 rawN = normalMatrix * normData.xyz;
    float rawNLenSq = dot(rawN, rawN);
    bool validN = !any(isnan(rawN)) && !any(isinf(rawN)) && rawNLenSq > 1e-12;
    vec3 N = validN ? (rawN * inversesqrt(rawNLenSq)) : vec3(0.0);
    vec3 L = normalize(lightPosition - posEye);
    vec3 E = normalize(-posEye);
    vec3 R = normalize(-reflect(L, N));

    const vec4 lightAmbient = vec4(0.4, 0.4, 0.4, 1.0);
    const vec4 lightDiffuse = vec4(0.5, 0.5, 0.5, 1.0);
    const vec4 lightSpecular = vec4(0.25, 0.25, 0.25, 1.0);
    float specShadow = shadow - shadowIntensity;

    vec4 Idiff = lightDiffuse * max(dot(N, L), 0.0);
    vec4 Ispec = specShadow * lightSpecular * pow(max(dot(R, E), 0.0), 3.0);

    fragColor = shadow * fragmentColor * (Idiff + Ispec + lightAmbient);
}
