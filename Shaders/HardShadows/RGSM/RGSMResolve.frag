#version 450 core

layout(std430, binding = 0) readonly buffer RGSMParams {
    uint minTanXBits;
    uint maxTanXBits;
    uint minTanYBits;
    uint maxTanYBits;
    uint maxRecvEyeZBits;
    uint validSampleCount;
    uint pad0;
    uint pad1;
    mat4 lightProj;
    mat4 lightMVP;
    float lightNear;
    float lightFar;
    float pad2;
    float pad3;
}
rgsm;

layout(std430, binding = 1) readonly buffer ScenePositions {
    vec4 positions[];
};

layout(std430, binding = 2) readonly buffer SceneIndices {
    uvec4 indices[];
};

layout(std430, binding = 3) readonly buffer TriAdjacency {
    uvec4 adjacency[];
};

uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform sampler2D colorMap;
uniform usampler2D rgsmTriIdTex;
uniform sampler2D rgsmDepthTex;

uniform mat4 MV;
uniform mat4 lightViewModel;
uniform mat3 normalMatrix;
uniform vec3 lightPosition;
uniform vec3 lightPosObj;
uniform float shadowIntensity;
uniform float rayBias;
uniform float rayBiasSq;
uniform int windowWidth;
uniform int windowHeight;
uniform int rgsmSize;
uniform uint numTriangles;

layout(location = 0) out vec4 fragColor;

// Exact object-space Möller-Trumbore ray-triangle consistency and depth test.
// Returns:
//   0 = ray missed triangle (or invalid/degenerate)
//   1 = strictly shadowed (occluder lies between receiver and light beyond ray bias)
//   2 = consistent hit at/behind receiver or beyond light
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

bool containsId(uint arr[9], int count, uint id) {
    for (int i = 0; i < count; ++i) {
        if (arr[i] == id) {
            return true;
        }
    }
    return false;
}

bool containsAdjId(uint arr[27], int count, uint id) {
    for (int i = 0; i < count; ++i) {
        if (arr[i] == id) {
            return true;
        }
    }
    return false;
}

float linearizeLightDepth(float d) {
    float ndcZ = d * 2.0 - 1.0;
    return rgsm.lightProj[3][2] / (ndcZ + rgsm.lightProj[2][2]);
}

bool evaluateNeighborhoodAndAdjacency(vec2 uv, vec3 sampleOrigin, vec3 toLight, float distSq, out bool anyConsistent) {
    ivec2 center = clamp(ivec2(floor(uv * float(rgsmSize))), ivec2(0), ivec2(rgsmSize - 1));
    anyConsistent = false;

    uint cand[9];
    int candCount = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        int ty = clamp(center.y + dy, 0, rgsmSize - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int tx = clamp(center.x + dx, 0, rgsmSize - 1);
            uint id = texelFetch(rgsmTriIdTex, ivec2(tx, ty), 0).r;
            if (id != 0u && !containsId(cand, candCount, id)) {
                cand[candCount++] = id;
            }
        }
    }

    // Phase A: test unique triangles in the 3x3 neighborhood.
    for (int i = 0; i < candCount; ++i) {
        int res = testTriangleRay(cand[i], sampleOrigin, toLight, distSq);
        if (res == 1) {
            return false;
        }
        if (res == 2) {
            anyConsistent = true;
        }
    }

    // Phase B: RGSM(adjacency) expansion over 1-ring adjacent triangles.
    uint adjTested[27];
    int adjTestedCount = 0;
    for (int i = 0; i < candCount && adjTestedCount < 27; ++i) {
        uint id = cand[i];
        if (id == 0u || id > numTriangles) {
            continue;
        }
        uvec4 adj = adjacency[id - 1u];
        uint neighbors[3] = uint[3](adj.x, adj.y, adj.z);
        for (int k = 0; k < 3 && adjTestedCount < 27; ++k) {
            uint nid = neighbors[k];
            if (nid == 0u || containsId(cand, candCount, nid) || containsAdjId(adjTested, adjTestedCount, nid)) {
                continue;
            }
            adjTested[adjTestedCount++] = nid;
            int res = testTriangleRay(nid, sampleOrigin, toLight, distSq);
            if (res == 1) {
                return false;
            }
            if (res == 2) {
                anyConsistent = true;
            }
        }
    }

    return true;
}

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    if (px.x >= windowWidth || px.y >= windowHeight) {
        discard;
    }

    vec4 vertex = texelFetch(vertexMap, px, 0);
    if (vertex.w == 0.0) {
        discard;
    }

    vec4 normData = texelFetch(normalMap, px, 0);
    float rawObjNLenSq = dot(normData.xyz, normData.xyz);
    bool validObjN = !any(isnan(normData.xyz)) && !any(isinf(normData.xyz)) && rawObjNLenSq > 1e-12;

    bool lit = true;
    if (!validObjN) {
        lit = false;
    } else {
        vec3 shadowN = normData.xyz * inversesqrt(rawObjNLenSq);
        if (normData.w < 0.5) {
            shadowN = -shadowN;
        }

        vec3 toLight = lightPosObj - vertex.xyz;
        float distSq = dot(toLight, toLight);
        if (distSq <= 1e-10 || dot(shadowN, toLight) <= 0.0) {
            lit = false;
        } else if (rgsm.validSampleCount > 0u) {
            vec3 sampleOrigin = vertex.xyz + shadowN * rayBias;
            vec4 clip = rgsm.lightMVP * vec4(sampleOrigin, 1.0);
            if (clip.w > 0.0) {
                vec3 ndc = clip.xyz / clip.w;
                vec2 uv = ndc.xy * 0.5 + 0.5;
                if (all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0))) && ndc.z < 1.0) {
                    vec2 texPos = uv * float(rgsmSize) - 0.5;
                    ivec2 base = ivec2(floor(texPos));
                    vec2 frac = clamp(texPos - vec2(base), vec2(0.0), vec2(1.0));
                    ivec2 c00 = clamp(base, ivec2(0), ivec2(rgsmSize - 1));
                    ivec2 c10 = clamp(base + ivec2(1, 0), ivec2(0), ivec2(rgsmSize - 1));
                    ivec2 c01 = clamp(base + ivec2(0, 1), ivec2(0), ivec2(rgsmSize - 1));
                    ivec2 c11 = clamp(base + ivec2(1, 1), ivec2(0), ivec2(rgsmSize - 1));

                    uint t00 = texelFetch(rgsmTriIdTex, c00, 0).r;
                    uint t10 = texelFetch(rgsmTriIdTex, c10, 0).r;
                    uint t01 = texelFetch(rgsmTriIdTex, c01, 0).r;
                    uint t11 = texelFetch(rgsmTriIdTex, c11, 0).r;

                    float d00 = texelFetch(rgsmDepthTex, c00, 0).r;
                    float d10 = texelFetch(rgsmDepthTex, c10, 0).r;
                    float d01 = texelFetch(rgsmDepthTex, c01, 0).r;
                    float d11 = texelFetch(rgsmDepthTex, c11, 0).r;

                    vec3 pLV = (lightViewModel * vec4(sampleOrigin, 1.0)).xyz;
                    float sRecv = -pLV.z;
                    vec3 nLV = normalize(mat3(lightViewModel) * shadowN);
                    vec3 viewDir = normalize(pLV);
                    float cosTheta = max(abs(dot(nLV, viewDir)), 0.05);
                    float tanTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta)) / cosTheta;
                    float halfW = 1.0 / max(abs(rgsm.lightProj[0][0]), 1e-6);
                    float halfH = 1.0 / max(abs(rgsm.lightProj[1][1]), 1e-6);
                    float texelWorld = sRecv * 2.0 * max(halfW, halfH) / float(rgsmSize);
                    float slopeMargin = min(texelWorld * (1.5 * tanTheta + 1.0), 0.05 * sRecv) + 4.0 * rayBias;

                    float s00 = linearizeLightDepth(d00);
                    float s10 = linearizeLightDepth(d10);
                    float s01 = linearizeLightDepth(d01);
                    float s11 = linearizeLightDepth(d11);
                    float sMin = min(min(s00, s10), min(s01, s11));
                    float sMax = max(max(s00, s10), max(s01, s11));
                    bool all4NonEmpty = (min(min(t00, t10), min(t01, t11)) != 0u);

                    // Tier 1: Uniform-ID fast path.
                    if (t00 == t10 && t00 == t01 && t00 == t11) {
                        if (t00 == 0u) {
                            lit = true;
                        } else {
                            int r = testTriangleRay(t00, sampleOrigin, toLight, distSq);
                            if (r == 1) {
                                lit = false;
                            } else if (r == 2) {
                                lit = true;
                            } else {
                                bool anyConsistent = false;
                                lit = evaluateNeighborhoodAndAdjacency(uv, sampleOrigin, toLight, distSq,
                                                                       anyConsistent);
                                if (lit && !anyConsistent && all4NonEmpty && sMax < sRecv - slopeMargin) {
                                    float sInterp = mix(mix(s00, s10, frac.x), mix(s01, s11, frac.x), frac.y);
                                    if (sInterp < sRecv - slopeMargin) {
                                        lit = false;
                                    }
                                }
                            }
                        }
                    } else if (all4NonEmpty && sMax < sRecv - slopeMargin &&
                               (sMax - sMin) < max(4.0 * texelWorld, 0.02 * sRecv)) {
                        // Tier 2: Coherent-occluded-interior fast path.
                        lit = false;
                    } else {
                        // Tier 3: Boundary / contact analytical RGSM + adjacency + GSM depth fallback.
                        bool anyConsistent = false;
                        lit = evaluateNeighborhoodAndAdjacency(uv, sampleOrigin, toLight, distSq, anyConsistent);
                        if (lit && !anyConsistent && all4NonEmpty && sMax < sRecv - slopeMargin) {
                            float sInterp = mix(mix(s00, s10, frac.x), mix(s01, s11, frac.x), frac.y);
                            if (sInterp < sRecv - slopeMargin) {
                                lit = false;
                            }
                        }
                    }
                }
            }
        }
    }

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
