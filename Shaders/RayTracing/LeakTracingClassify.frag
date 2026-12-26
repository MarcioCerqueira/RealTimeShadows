#version 450 core
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable

layout(early_fragment_tests) in;

layout(std430, binding = 0) buffer HybridIndirectHeader {
    uint count;
    uint instanceCount;
    uint first;
    uint baseInstance;
}
indirectHeader;

layout(std430, binding = 1) writeonly buffer HybridBoundaryRays {
    vec4 boundaryRays[];
};

layout(std430, binding = 2) writeonly buffer HybridBoundaryPixels {
    uvec2 boundaryPixels[];
};

layout(r32ui, binding = 0) writeonly uniform uimage2D leakMaskCurr;

uniform usampler2D leakMaskPrev;
uniform sampler2D shadowMapDepth;
uniform sampler2D texture0;
uniform sampler2D texture1;
uniform sampler2D texture2;
uniform int useTextureForColoring;
uniform int useMeshColor;
uniform vec3 lightPosition;
uniform vec3 lightPosObj;
uniform float shadowIntensity;
uniform float rayBias;
uniform float shadowMapSize;
uniform float zNear;
uniform float zFar;
uniform float lightDepthMin;
uniform float lightDepthMax;
uniform uint maxBoundaryRays;
uniform mat4 prevMVP;
uniform vec2 resolution;
uniform vec2 invResolution;
uniform int hasPrevFrame;
uniform int enableRayRemoval;
uniform uint frameIndex;

in vec3 vPosObj;
in vec3 vNormalObj;
in vec3 vPosEye;
in vec3 vNormalEye;
in vec4 vShadowCoord;
in vec3 vTexCoord;
in vec3 vMeshColor;

layout(location = 0) out vec4 fragColor;

vec3 evaluateSceneColor() {
    if (useTextureForColoring != 0) {
        if (vTexCoord.z > 0.99 && vTexCoord.z < 1.001) {
            return texture(texture0, vTexCoord.xy).rgb;
        }
        if (vTexCoord.z > 1.999 && vTexCoord.z < 2.001) {
            return texture(texture1, vTexCoord.xy).rgb;
        }
        if (vTexCoord.z > 2.999 && vTexCoord.z < 3.001) {
            return texture(texture2, vTexCoord.xy).rgb;
        }
        return vMeshColor;
    }
    if (useMeshColor != 0) {
        return vMeshColor;
    }
    return vec3(0.04, 0.04, 0.04);
}

float linearizeCamDepth(float z) {
    float zNdc = 2.0 * z - 1.0;
    return (2.0 * zNear * zFar) / max(zFar + zNear - zNdc * (zFar - zNear), 1e-6);
}

float linearizeLightTight(float d) {
    float zNdc = 2.0 * d - 1.0;
    float eyeZ = (2.0 * zNear * zFar) / max(zFar + zNear - zNdc * (zFar - zNear), 1e-6);
    return clamp((eyeZ - lightDepthMin) / max(lightDepthMax - lightDepthMin, 1e-4), 0.0, 1.0);
}

vec4 linearizeLightTight(vec4 d) {
    vec4 zNdc = 2.0 * d - 1.0;
    vec4 eyeZ = (2.0 * zNear * zFar) / max(vec4(zFar + zNear) - zNdc * (zFar - zNear), vec4(1e-6));
    return clamp((eyeZ - vec4(lightDepthMin)) / max(lightDepthMax - lightDepthMin, 1e-4), 0.0, 1.0);
}

float bilerpGather(vec4 g, vec2 f) {
    // OpenGL textureGather order: .w=(0,0), .z=(1,0), .x=(0,1), .y=(1,1)
    return mix(mix(g.w, g.z, f.x), mix(g.x, g.y, f.x), f.y);
}

float chebyshevUpperBound(float m1, float m2, float t, float minVar) {
    if (t <= m1) {
        return 1.0;
    }
    float variance = max(m2 - m1 * m1, minVar);
    float diff = t - m1;
    return variance / (variance + diff * diff);
}

void main() {
    vec3 sceneColor = evaluateSceneColor();
    vec3 normalEye = normalize(vNormalEye);
    vec3 lightDirEye = normalize(lightPosition - vPosEye);
    float nDotL = max(dot(normalEye, lightDirEye), 0.0);

    const float kAmbient = 0.4;
    const float kDiffuse = 0.5;
    const float kSpecular = 0.25;

    float baseLighting = kAmbient + kDiffuse * nDotL;
    vec3 darkColor = sceneColor * (shadowIntensity * baseLighting);

    vec3 shadowN = normalize(vNormalObj);
    if (!gl_FrontFacing) {
        shadowN = -shadowN;
    }

    vec3 toLightObj = lightPosObj - vPosObj;
    float distSq = dot(toLightObj, toLightObj);
    bool frontFacing = (distSq > 1e-10 && dot(shadowN, toLightObj) > 0.0);

    // History packing: bit0=LTT, bit1=ST, bit2=RS, bit3=valid, bits4..31=28-bit window depth
    uint packedDepthBits = uint(clamp(gl_FragCoord.z, 0.0, 1.0) * 268435455.0 + 0.5) << 4u;

    bool st = false;
    bool emit = false;
    bool needLitColor = false;
    vec3 outColor = darkColor;

    if (frontFacing) {
        // Step 1 & 2: On-the-fly 2x2 gather LtEVSM (Kern, Brüll, & Grosch 2024, Section 3.2 & Eq. 3)
        vec3 sc = (vShadowCoord.w > 0.0) ? (vShadowCoord.xyz / vShadowCoord.w) : vec3(-1.0);
        bool inFrustum = (vShadowCoord.w > 0.0) && all(greaterThan(sc, vec3(0.0))) && all(lessThan(sc, vec3(1.0)));

        bool lttInit = true;
        if (inFrustum) {
            vec2 texelPos = sc.xy * shadowMapSize - 0.5;
            vec2 f = fract(texelPos);
            vec2 gatherUv = (floor(texelPos) + 1.0) / shadowMapSize;
            vec4 rawZ = textureGather(shadowMapDepth, gatherUv, 0);
            vec4 zLin = linearizeLightTight(rawZ);
            float dLin = linearizeLightTight(sc.z);

            // Receiver-shifted EVSM warps (cPos=20, cNeg=5, minVar=1e-10) avoid fp32 overflow/cancellation.
            vec4 dz = zLin - vec4(dLin);
            vec4 wPos = exp(clamp(20.0 * dz, -40.0, 40.0));
            vec4 wNeg = -exp(clamp(-5.0 * dz, -40.0, 40.0));

            float pPos = chebyshevUpperBound(bilerpGather(wPos, f), bilerpGather(wPos * wPos, f), 1.0, 1e-10);
            float pNeg = chebyshevUpperBound(bilerpGather(wNeg, f), bilerpGather(wNeg * wNeg, f), -1.0, 1e-10);
            float sHat = min(pPos, pNeg);

            st = (sHat < 0.5);
            lttInit = (sHat > 0.01) && (sHat < 0.99);
        }

        // Step 3: Temporal reprojection against previous frame's packed mask + depth.
        bool reprojOk = false;
        ivec2 prevI = ivec2(0);
        if (hasPrevFrame != 0) {
            vec4 prevClip = prevMVP * vec4(vPosObj, 1.0);
            if (prevClip.w > 0.0) {
                vec3 prevNdc = prevClip.xyz / prevClip.w;
                vec2 prevUv = prevNdc.xy * 0.5 + 0.5;
                float prevReprojDepth = prevNdc.z * 0.5 + 0.5;
                if (all(greaterThanEqual(prevUv, vec2(0.0))) && all(lessThan(prevUv, vec2(1.0)))) {
                    prevI = clamp(ivec2(floor(prevUv * resolution)), ivec2(0), ivec2(resolution) - ivec2(1));
                    uint cPack = texelFetch(leakMaskPrev, prevI, 0).r;
                    if ((cPack & 8u) != 0u) {
                        float storedZ = float(cPack >> 4u) * (1.0 / 268435455.0);
                        float linStored = linearizeCamDepth(storedZ);
                        float linReproj = linearizeCamDepth(prevReprojDepth);
                        reprojOk = abs(linStored - linReproj) <= max(0.02 * linReproj, 0.05);
                    }
                }
            }
        }

        // Step 4 (ER, Eq. 6) & Step 5 (RR, Eq. 8) using 4-frame cyclic 2x2 gather covering 3x3 neighborhood.
        bool dispatchRay = true;
        if (reprojOk) {
            vec2 qOff = vec2(float(frameIndex & 1u), float((frameIndex >> 1u) & 1u));
            vec2 maskGatherUv = (vec2(prevI) + qOff) * invResolution;
            uvec4 m4 = textureGather(leakMaskPrev, maskGatherUv, 0);

            bool anyExpand = false;
            bool allRemove = true;
            for (int i = 0; i < 4; ++i) {
                uint m = m4[i];
                bool mValid = (m & 8u) != 0u;
                bool mLtt = (m & 1u) != 0u;
                bool mSt = (m & 2u) != 0u;
                bool mRs = (m & 4u) != 0u;
                anyExpand = anyExpand || (!mValid) || (mLtt && (mRs != st)) || (mSt != st);
                allRemove = allRemove && mValid && (st == mSt) && (!mLtt || (st == mRs));
            }

            if (!lttInit) {
                dispatchRay = anyExpand;
            } else {
                dispatchRay = !(enableRayRemoval != 0 && allRemove);
            }
        }

        needLitColor = (!st) || dispatchRay;
        emit = dispatchRay && !gl_HelperInvocation;
    }

    vec3 litColor = darkColor;
    if (needLitColor) {
        vec3 viewDirEye = normalize(-vPosEye);
        vec3 reflectDir = normalize(normalEye * (2.0 * dot(normalEye, lightDirEye)) - lightDirEye);
        float rDotE = max(dot(reflectDir, viewDirEye), 0.0);
        float rDotE3 = rDotE * rDotE * rDotE;
        litColor = sceneColor * (baseLighting + (1.0 - shadowIntensity) * kSpecular * rDotE3);
        if (frontFacing && !emit && !st) {
            outColor = litColor;
        }
    }

    uint maskEntry = 8u | ((frontFacing && st) ? 2u : 0u) | packedDepthBits;

#if defined(GL_KHR_shader_subgroup_basic) && defined(GL_KHR_shader_subgroup_ballot)
    uvec4 ballot = subgroupBallot(emit);
    uint subgroupCount = subgroupBallotBitCount(ballot);
    if (subgroupCount > 0u) {
        uint firstLane = subgroupBallotFindLSB(ballot);
        uint base = 0u;
        if (gl_SubgroupInvocationID == firstLane) {
            base = atomicAdd(indirectHeader.count, subgroupCount);
        }
        base = subgroupBroadcast(base, firstLane);
        if (emit) {
            uint slot = base + subgroupBallotExclusiveBitCount(ballot);
            if (slot < maxBoundaryRays) {
                boundaryRays[slot] = vec4(vPosObj + shadowN * rayBias, rayBias * 0.5);
                uint px = uint(gl_FragCoord.x);
                uint py = uint(gl_FragCoord.y);
                boundaryPixels[slot] =
                    uvec2((px & 0xFFFFu) | ((py & 0xFFFFu) << 16u), packUnorm4x8(vec4(clamp(litColor, 0.0, 1.0), 1.0)));
                // Tentative RS=1 (shadowed); LeakTracingResolve.frag clears bit 2 if the ray is lit.
                maskEntry = 8u | 1u | (st ? 2u : 0u) | 4u | packedDepthBits;
            } else {
                outColor = st ? darkColor : litColor;
            }
        }
    }
#else
    if (emit) {
        uint slot = atomicAdd(indirectHeader.count, 1u);
        if (slot < maxBoundaryRays) {
            boundaryRays[slot] = vec4(vPosObj + shadowN * rayBias, rayBias * 0.5);
            uint px = uint(gl_FragCoord.x);
            uint py = uint(gl_FragCoord.y);
            boundaryPixels[slot] =
                uvec2((px & 0xFFFFu) | ((py & 0xFFFFu) << 16u), packUnorm4x8(vec4(clamp(litColor, 0.0, 1.0), 1.0)));
            maskEntry = 8u | 1u | (st ? 2u : 0u) | 4u | packedDepthBits;
        } else {
            outColor = st ? darkColor : litColor;
        }
    }
#endif

    if (!gl_HelperInvocation) {
        imageStore(leakMaskCurr, ivec2(gl_FragCoord.xy), uvec4(maskEntry, 0u, 0u, 0u));
    }

    fragColor = vec4(outColor, 1.0);
}
