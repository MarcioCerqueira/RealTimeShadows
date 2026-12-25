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

uniform sampler2DShadow shadowMapCompare;
uniform sampler2D texture0;
uniform sampler2D texture1;
uniform sampler2D texture2;
uniform int useTextureForColoring;
uniform int useMeshColor;
uniform vec3 lightPosition;
uniform vec3 lightPosObj;
uniform float shadowIntensity;
uniform float rayBias;
uniform float shadowMapTexelSize;
uniform uint maxBoundaryRays;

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

void main() {
    // Evaluate screen-space shadow-coordinate derivatives in uniform control flow before branching.
    vec3 sc = (vShadowCoord.w > 0.0) ? (vShadowCoord.xyz / vShadowCoord.w) : vec3(0.0);
    vec3 dscdx = dFdx(sc);
    vec3 dscdy = dFdy(sc);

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

    bool emit = false;
    bool needLitColor = false;
    vec3 outColor = darkColor;

    if (distSq > 1e-10 && dot(shadowN, toLightObj) > 0.0) {
        float invDist = inversesqrt(distSq);
        vec3 lightDirObj = toLightObj * invDist;
        float nDotLObj = dot(shadowN, lightDirObj);

        float border = 2.5 * shadowMapTexelSize;
        bool uncertain = (vShadowCoord.w <= 0.0) || (nDotLObj < 0.12) || (sc.x < border) || (sc.x > 1.0 - border) ||
                         (sc.y < border) || (sc.y > 1.0 - border) || (sc.z <= 0.0) || (sc.z >= 1.0);

        if (!uncertain) {
            float det = dscdx.x * dscdy.y - dscdx.y * dscdy.x;
            vec2 dzduv = vec2(0.0);
            bool slopeOk = (abs(det) > 1e-12);
            if (slopeOk) {
                float invDet = 1.0 / det;
                dzduv = vec2(dscdy.y * dscdx.z - dscdx.y * dscdy.z, -dscdy.x * dscdx.z + dscdx.x * dscdy.z) * invDet;
                slopeOk = all(lessThanEqual(abs(dzduv * shadowMapTexelSize), vec2(0.005)));
            }

            if (!slopeOk) {
                uncertain = true;
            } else {
                // Offsets < 1.0 guarantee overlapping bilinear 2x2 footprints with zero central blind spot (full 3.5x3.5
                // texel span).
                float off = 0.75 * shadowMapTexelSize;
                vec2 o0 = vec2(-off, -off);
                vec2 o1 = vec2(off, -off);
                vec2 o2 = vec2(-off, off);
                vec2 o3 = vec2(off, off);

                float sum = texture(shadowMapCompare, vec3(sc.xy + o0, sc.z + dot(dzduv, o0))) +
                            texture(shadowMapCompare, vec3(sc.xy + o1, sc.z + dot(dzduv, o1))) +
                            texture(shadowMapCompare, vec3(sc.xy + o2, sc.z + dot(dzduv, o2))) +
                            texture(shadowMapCompare, vec3(sc.xy + o3, sc.z + dot(dzduv, o3)));

                if (sum >= 3.999) {
                    needLitColor = true;
                } else if (sum > 0.001) {
                    uncertain = true;
                }
            }
        }

        if (uncertain) {
            needLitColor = true;
            emit = !gl_HelperInvocation;
        }
    }

    vec3 litColor = darkColor;
    if (needLitColor) {
        vec3 viewDirEye = normalize(-vPosEye);
        vec3 reflectDir = normalize(normalEye * (2.0 * dot(normalEye, lightDirEye)) - lightDirEye);
        float rDotE = max(dot(reflectDir, viewDirEye), 0.0);
        float rDotE3 = rDotE * rDotE * rDotE;
        litColor = sceneColor * (baseLighting + (1.0 - shadowIntensity) * kSpecular * rDotE3);
        if (!emit) {
            outColor = litColor;
        }
    }

    fragColor = vec4(outColor, 1.0);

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
        }
    }
#endif
}
