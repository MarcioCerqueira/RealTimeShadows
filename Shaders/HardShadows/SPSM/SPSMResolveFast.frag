#version 450 core

layout(std430, binding = 0) buffer SPSMParams {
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

layout(std430, binding = 3) writeonly buffer BoundaryPixels {
    uint boundaryPixels[];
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
uniform int windowWidth;
uniform int windowHeight;
uniform int spsmSize;
uniform uint numTriangles;
uniform uint maxBoundaryPixels;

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

vec4 linearizeLightDepth4(vec4 d) {
    vec4 ndcZ = d * 2.0 - 1.0;
    return vec4(spsm.lightProj[3][2]) / (ndcZ + vec4(spsm.lightProj[2][2]));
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

    bool resolved = false;
    bool lit = true;

    if (!validObjN) {
        resolved = true;
        lit = false;
    } else {
        vec3 shadowN = normData.xyz * inversesqrt(rawObjNLenSq);
        if (normData.w < 0.5) {
            shadowN = -shadowN;
        }

        vec3 toLight = lightPosObj - vertex.xyz;
        float distSq = dot(toLight, toLight);
        if (distSq <= 1e-10 || dot(shadowN, toLight) <= 0.0) {
            resolved = true;
            lit = false;
        } else if (spsm.validSampleCount == 0u) {
            resolved = true;
            lit = true;
        } else {
            vec3 sampleOrigin = vertex.xyz + shadowN * rayBias;
            vec4 clip = spsm.lightMVP * vec4(sampleOrigin, 1.0);
            if (clip.w <= 0.0) {
                resolved = true;
                lit = true;
            } else {
                vec3 ndc = clip.xyz / clip.w;
                vec2 uv = ndc.xy * 0.5 + 0.5;
                if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || ndc.z >= 1.0) {
                    resolved = true;
                    lit = true;
                } else {
                    ivec2 center = clamp(ivec2(floor(uv * float(spsmSize))), ivec2(0), ivec2(spsmSize - 1));
                    uint centerStd = texelFetch(spsmStdTriIdTex, center, 0).r;
                    uint centerCons = texelFetch(spsmConsTriIdTex, center, 0).r;

                    if (centerStd == 0u && centerCons == 0u) {
                        resolved = true;
                        lit = true;
                    } else {
                        int rCons = (centerCons != 0u) ? testTriangleRay(centerCons, sampleOrigin, toLight, distSq) : 0;
                        if (rCons == 1) {
                            resolved = true;
                            lit = false;
                        }

                        int rStd = rCons;
                        if (!resolved) {
                            rStd = (centerStd != 0u && centerStd != centerCons)
                                       ? testTriangleRay(centerStd, sampleOrigin, toLight, distSq)
                                       : rCons;
                            if (rStd == 1) {
                                resolved = true;
                                lit = false;
                            }
                        }

                        if (!resolved) {
                            vec3 pLV = (lightViewModel * vec4(sampleOrigin, 1.0)).xyz;
                            float sRecv = -pLV.z;
                            vec3 nLV = normalize(mat3(lightViewModel) * shadowN);
                            vec3 viewDir = normalize(pLV);
                            float cosTheta = max(abs(dot(nLV, viewDir)), 0.05);
                            float tanTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta)) / cosTheta;
                            float halfW = 1.0 / max(abs(spsm.lightProj[0][0]), 1e-6);
                            float halfH = 1.0 / max(abs(spsm.lightProj[1][1]), 1e-6);
                            float texelWorld = sRecv * 2.0 * max(halfW, halfH) / float(spsmSize);
                            float slopeMargin =
                                min(texelWorld * (1.5 * tanTheta + 1.0), 0.05 * sRecv) + 4.0 * rayBias;
                            float thresh = sRecv - slopeMargin;

                            // Stage 1a: center-texel conservative self-hit fast path (2-layer peeling aware).
                            if (rStd == 2) {
                                if (centerCons == 0u ||
                                    linearizeLightDepth(texelFetch(spsmConsDepthTex, center, 0).r) >= thresh) {
                                    resolved = true;
                                    lit = true;
                                }
                            } else if (rCons == 2) {
                                if (centerStd == 0u ||
                                    linearizeLightDepth(texelFetch(spsmStdDepthTex, center, 0).r) >= thresh) {
                                    resolved = true;
                                    lit = true;
                                }
                            }

                            // Stage 1b: 2x2 textureGather coherent shadowed / coherent lit interior fast paths.
                            if (!resolved) {
                                uvec4 tStd = textureGather(spsmStdTriIdTex, uv, 0);
                                vec4 sStd = linearizeLightDepth4(textureGather(spsmStdDepthTex, uv, 0));
                                float sMin = min(min(sStd.x, sStd.y), min(sStd.z, sStd.w));
                                float sMax = max(max(sStd.x, sStd.y), max(sStd.z, sStd.w));
                                bool all4StdNonEmpty = (min(min(tStd.x, tStd.y), min(tStd.z, tStd.w)) != 0u);

                                if (all4StdNonEmpty && sMax < thresh &&
                                    (sMax - sMin) < max(4.0 * texelWorld, 0.02 * sRecv)) {
                                    resolved = true;
                                    lit = false;
                                } else {
                                    bool stdClear = (tStd.x == 0u || sStd.x >= thresh) &&
                                                    (tStd.y == 0u || sStd.y >= thresh) &&
                                                    (tStd.z == 0u || sStd.z >= thresh) &&
                                                    (tStd.w == 0u || sStd.w >= thresh);
                                    if (stdClear) {
                                        uvec4 tCons = textureGather(spsmConsTriIdTex, uv, 0);
                                        vec4 sCons = linearizeLightDepth4(textureGather(spsmConsDepthTex, uv, 0));
                                        bool consClear = (tCons.x == 0u || sCons.x >= thresh) &&
                                                         (tCons.y == 0u || sCons.y >= thresh) &&
                                                         (tCons.z == 0u || sCons.z >= thresh) &&
                                                         (tCons.w == 0u || sCons.w >= thresh);
                                        if (consClear) {
                                            resolved = true;
                                            lit = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (!resolved) {
        uint slot = atomicAdd(spsm.drawCount, 1u);
        if (slot < maxBoundaryPixels) {
            boundaryPixels[slot] = (uint(px.y) << 16u) | uint(px.x);
        }
        discard;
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
