#version 450 core

uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform sampler2D shadowMap;
uniform sampler2D hardShadowMap;
uniform sampler2D hierarchicalShadowMap;
uniform mat4 lightMVP;
uniform mat4 inverseLightMVP;
uniform mat4 MVP;
uniform mat4 MV;
uniform mat3 normalMatrix;
uniform float shadowIntensity;
uniform float fov;
uniform float zNear;
uniform float zFar;
uniform float blockerThreshold;
uniform int kernelSize;
uniform int blockerSearchSize;
uniform int lightSourceRadius;
uniform int windowWidth;
uniform int windowHeight;
uniform int shadowMapWidth;
uniform int shadowMapHeight;
uniform int SSPCSS;
uniform int SSABSS;
uniform int SSSM;
uniform int SSRBSSM;

in vec2 f_texcoord;

layout(location = 0) out vec4 fragColor;

const vec2 POISSON_16[16] = vec2[](
    vec2(-0.94201624, -0.39906216), vec2(0.94558609, -0.76890725),
    vec2(-0.094184101, -0.92938870), vec2(0.34495938, 0.29387760),
    vec2(-0.91588581, 0.45771432), vec2(-0.81544232, -0.87912464),
    vec2(-0.38277543, 0.27676845), vec2(0.97484398, 0.75648379),
    vec2(0.44323325, -0.97511554), vec2(0.53742981, -0.47373420),
    vec2(-0.26496911, -0.41893023), vec2(0.79197514, 0.19090188),
    vec2(-0.24188840, 0.99706507), vec2(-0.81409955, 0.91437590),
    vec2(0.19984126, 0.78641367), vec2(0.14383161, -0.14100790)
);

float linearizeEyeDepth(float depth) {
    float zNdc = 2.0 * depth - 1.0;
    return (2.0 * zNear * zFar) / (zFar + zNear - zNdc * (zFar - zNear));
}

float computeBlockerSearchWidthUV(float receiverEyeZ) {
    float frustumWidthAtZ = 2.0 * receiverEyeZ * tan(radians(fov) * 0.5);
    return clamp(float(lightSourceRadius) / max(frustumWidthAtZ, 1e-4), 0.002, 0.15);
}

float computePenumbraWorld(float blockerEyeZ, float receiverEyeZ) {
    if (blockerEyeZ <= 0.0 || blockerEyeZ >= receiverEyeZ) {
        return 0.0;
    }
    return float(lightSourceRadius) * ((receiverEyeZ - blockerEyeZ) / blockerEyeZ);
}

vec2 projectWorldRadiusToScreenUV(float rWorld, float deye) {
    float aspect = float(windowWidth) / max(float(windowHeight), 1.0);
    float ry = clamp(rWorld / max(2.0 * deye * tan(radians(fov) * 0.5), 1e-4), 0.0, 0.15);
    float rx = ry / aspect;
    return vec2(rx, ry);
}

float crossBilateralWeight(vec2 neighborUV, vec3 centerPosEye, vec3 centerNormalEye, float centerEyeZ) {
    vec4 vN = texture(vertexMap, neighborUV);
    if (vN.w == 0.0) {
        return 0.0;
    }
    vec4 nSample = texture(normalMap, neighborUV);
    vec3 pN = (MV * vN).xyz;
    vec3 nN = normalize(normalMatrix * nSample.xyz);
    if (!bool(nSample.w)) {
        nN = -nN;
    }
    float planeDist = abs(dot(pN - centerPosEye, centerNormalEye));
    float depthSigma = max(0.02 * centerEyeZ, 0.5);
    float nDot = max(dot(centerNormalEye, nN), 0.0);
    return exp(-0.5 * (planeDist * planeDist) / (depthSigma * depthSigma)) * step(0.7, nDot);
}

float computeVisibilityFromHSM(vec4 normalizedShadowCoord, float searchHalfWidthUV) {
    float texelFootprint = max(2.0 * searchHalfWidthUV * float(shadowMapWidth), 1.0);
    int maxMip = int(floor(log2(float(shadowMapWidth))));
    int level = clamp(int(ceil(log2(texelFootprint))), 0, maxMip);
    ivec2 mipSize = textureSize(hierarchicalShadowMap, level);
    vec2 mipCoord = normalizedShadowCoord.xy * vec2(mipSize) - 0.5;
    ivec2 base = ivec2(floor(mipCoord));

    float minD = 1.0;
    float maxD = 0.0;
    for (int dy = 0; dy <= 1; dy++) {
        for (int dx = 0; dx <= 1; dx++) {
            ivec2 c = clamp(base + ivec2(dx, dy), ivec2(0), mipSize - ivec2(1));
            vec2 mm = texelFetch(hierarchicalShadowMap, c, level).xy;
            minD = min(minD, mm.x);
            maxD = max(maxD, mm.y);
        }
    }

    if (normalizedShadowCoord.z <= minD) {
        return 1.0;
    }
    if (normalizedShadowCoord.z > maxD) {
        return shadowIntensity;
    }
    return 0.555;
}

float computeAverageBlockerEyeDepthSSPCSS(vec3 pC, vec3 nC, float deye) {
    float ry = computeBlockerSearchWidthUV(deye);
    int halfFilter = max((blockerSearchSize - 1) / 2, 1);
    float stepY = ry / float(halfFilter);
    float sigmaSpace = max(ry / 2.5, 1e-5);
    float invTwoSigmaSq = 0.5 / (sigmaSpace * sigmaSpace);

    float weightedDepth = 0.0;
    float weightSum = 0.0;

    for (int i = -halfFilter; i <= halfFilter; i++) {
        float offset = float(i) * stepY;
        vec2 uv = f_texcoord + vec2(0.0, offset);
        vec2 sh = texture(hardShadowMap, uv).rg;
        if (sh.g > 0.0) {
            float spatialW = exp(-offset * offset * invTwoSigmaSq);
            float rangeW = crossBilateralWeight(uv, pC, nC, deye);
            float w = spatialW * rangeW;
            weightedDepth += w * sh.g;
            weightSum += w;
        }
    }

    if (weightSum <= 1e-6) {
        return -1.0;
    }
    return weightedDepth / weightSum;
}

float computeAverageBlockerEyeDepthPCF(vec4 normalizedShadowCoord, float receiverEyeZ) {
    float searchWidthUV = computeBlockerSearchWidthUV(receiverEyeZ);
    float sumEyeZ = 0.0;
    int numBlockers = 0;

    for (int i = 0; i < 16; i++) {
        float d = texture(shadowMap, normalizedShadowCoord.xy + POISSON_16[i] * searchWidthUV).z;
        if (normalizedShadowCoord.z > d) {
            sumEyeZ += linearizeEyeDepth(d);
            numBlockers++;
        }
    }

    if (numBlockers == 0) {
        return -1.0;
    }
    return sumEyeZ / float(numBlockers);
}

float computeAverageBlockerEyeDepthSSSM(vec4 normalizedShadowCoord, float receiverEyeZ) {
    float searchWidthUV = computeBlockerSearchWidthUV(receiverEyeZ);
    int halfFilter = max((blockerSearchSize - 1) / 2, 1);
    float uvStep = searchWidthUV / float(halfFilter);
    vec2 value = vec2(0.0);
    float centerDepthLin = linearizeEyeDepth(texture(shadowMap, normalizedShadowCoord.xy).z);

    for (int h = -halfFilter; h <= halfFilter; h++) {
        float offY = float(h) * uvStep;
        float neighborDepthLin = linearizeEyeDepth(texture(shadowMap, normalizedShadowCoord.xy + vec2(0.0, offY)).z);
        if (abs(centerDepthLin - neighborDepthLin) < max(blockerThreshold * zFar, 0.5)) {
            vec4 temp = vec4(normalizedShadowCoord.x, normalizedShadowCoord.y + offY, normalizedShadowCoord.zw);
            vec4 world = inverseLightMVP * temp;
            world /= world.w;
            vec4 camera = MVP * world;
            vec2 screenUV = ((camera.xy / camera.w) + 1.0) * 0.5;
            if (screenUV.x >= 0.0 && screenUV.x <= 1.0 && screenUV.y >= 0.0 && screenUV.y <= 1.0) {
                value += texture(hardShadowMap, screenUV).gb;
            }
        } else {
            for (int w = -halfFilter; w <= halfFilter; w++) {
                float offX = float(w) * uvStep;
                float d = texture(shadowMap, normalizedShadowCoord.xy + vec2(offX, offY)).z;
                if (normalizedShadowCoord.z > d) {
                    value.r += linearizeEyeDepth(d);
                    value.g += 1.0;
                }
            }
        }
    }

    if (value.g <= 0.0) {
        return -1.0;
    }
    return value.r / value.g;
}

float crossBilateralHorizontal(float radiusX, vec3 pC, vec3 nC, float deye, float centerShadow) {
    float minRadius = 0.5 / max(float(windowWidth), 1.0);
    if (radiusX <= minRadius) {
        return centerShadow;
    }

    int halfFilter = max((kernelSize - 1) / 2, 1);
    float stepX = radiusX / float(halfFilter);
    float sigmaSpace = max(radiusX / 2.5, 1e-5);
    float invTwoSigmaSq = 0.5 / (sigmaSpace * sigmaSpace);

    float sum = 0.0;
    float weightSum = 0.0;
    for (int i = -halfFilter; i <= halfFilter; i++) {
        float off = float(i) * stepX;
        vec2 uv = f_texcoord + vec2(off, 0.0);
        float sh = texture(hardShadowMap, uv).r;
        if (sh > 0.0) {
            float spatialW = exp(-off * off * invTwoSigmaSq);
            float rangeW = crossBilateralWeight(uv, pC, nC, deye);
            float w = spatialW * rangeW;
            sum += w * sh;
            weightSum += w;
        }
    }

    return (weightSum > 1e-6) ? (sum / weightSum) : centerShadow;
}

vec2 gaussianHorizontal(float radiusX, vec3 pC, vec3 nC, float deye) {
    float minRadius = 0.5 / max(float(windowWidth), 1.0);
    if (radiusX <= minRadius) {
        float sh = texture(hardShadowMap, f_texcoord).r;
        return vec2(sh, 1.0);
    }

    int halfFilter = max((kernelSize - 1) / 2, 1);
    float stepX = radiusX / float(halfFilter);
    float sigmaSpace = max(radiusX / 2.5, 1e-5);
    float invTwoSigmaSq = 0.5 / (sigmaSpace * sigmaSpace);

    float sum = 0.0;
    float weightSum = 0.0;
    for (int i = -halfFilter; i <= halfFilter; i++) {
        float off = float(i) * stepX;
        vec2 uv = f_texcoord + vec2(off, 0.0);
        float sh = texture(hardShadowMap, uv).r;
        if (sh > 0.0) {
            float spatialW = exp(-off * off * invTwoSigmaSq);
            float rangeW = crossBilateralWeight(uv, pC, nC, deye);
            float w = spatialW * rangeW;
            sum += w * sh;
            weightSum += w;
        }
    }

    return vec2(sum, max(weightSum, 1e-6));
}

void main() {
    vec3 shadow = texture(hardShadowMap, f_texcoord.xy).rgb;
    if (shadow.r <= 0.0) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.w == 0.0) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec4 nSample = texture(normalMap, f_texcoord);
    vec3 pC = (MV * vertex).xyz;
    vec3 nC = normalize(normalMatrix * nSample.xyz);
    if (!bool(nSample.w)) {
        nC = -nC;
    }
    float deye = max(-pC.z, zNear);

    vec4 shadowCoord = lightMVP * vertex;
    vec4 normalizedShadowCoord = shadowCoord / shadowCoord.w;
    float receiverEyeZ = linearizeEyeDepth(normalizedShadowCoord.z);

    if (SSPCSS == 1) {
        float blockerEyeZ = computeAverageBlockerEyeDepthSSPCSS(pC, nC, deye);
        float penumbraWorld = computePenumbraWorld(blockerEyeZ, receiverEyeZ);
        vec2 radii = projectWorldRadiusToScreenUV(penumbraWorld, deye);
        float blurred = crossBilateralHorizontal(radii.x, pC, nC, deye, shadow.r);
        fragColor = vec4(blurred, radii.y, 0.0, 1.0);
    } else if (SSABSS == 1) {
        float blockerEyeZ = computeAverageBlockerEyeDepthPCF(normalizedShadowCoord, receiverEyeZ);
        float penumbraWorld = computePenumbraWorld(blockerEyeZ, receiverEyeZ);
        vec2 radii = projectWorldRadiusToScreenUV(penumbraWorld, deye);
        // Zheng & Saito (2011) anisotropic foreshortening from surface normal relative to view
        vec3 nView = (nC.z < 0.0) ? -nC : nC;
        float cosX = clamp(nView.z / max(length(nView.xz), 1e-4), 0.15, 1.0);
        float cosY = clamp(nView.z / max(length(nView.yz), 1e-4), 0.15, 1.0);
        radii.x *= cosX;
        radii.y *= cosY;
        float blurred = crossBilateralHorizontal(radii.x, pC, nC, deye, shadow.r);
        fragColor = vec4(blurred, radii.y, 0.0, 1.0);
    } else if (SSSM == 1) {
        float blockerEyeZ = computeAverageBlockerEyeDepthSSSM(normalizedShadowCoord, receiverEyeZ);
        float penumbraWorld = computePenumbraWorld(blockerEyeZ, receiverEyeZ);
        vec2 radii = projectWorldRadiusToScreenUV(penumbraWorld, deye);
        vec2 partial = gaussianHorizontal(radii.x, pC, nC, deye);
        fragColor = vec4(shadow.r, radii.y, partial);
    } else if (SSRBSSM == 1) {
        float searchWidthUV = computeBlockerSearchWidthUV(receiverEyeZ);
        float visibility = computeVisibilityFromHSM(normalizedShadowCoord, searchWidthUV);
        if (visibility == 1.0) {
            fragColor = vec4(shadow.r, 0.0, 0.0, 1.0);
        } else if (visibility == shadowIntensity) {
            fragColor = vec4(shadowIntensity, 0.0, 0.0, 1.0);
        } else {
            float blockerEyeZ = computeAverageBlockerEyeDepthPCF(normalizedShadowCoord, receiverEyeZ);
            float penumbraWorld = computePenumbraWorld(blockerEyeZ, receiverEyeZ);
            vec2 radii = projectWorldRadiusToScreenUV(penumbraWorld, deye);
            vec3 nView = (nC.z < 0.0) ? -nC : nC;
            float cosX = clamp(nView.z / max(length(nView.xz), 1e-4), 0.15, 1.0);
            float cosY = clamp(nView.z / max(length(nView.yz), 1e-4), 0.15, 1.0);
            radii.x *= cosX;
            radii.y *= cosY;
            float blurred = crossBilateralHorizontal(radii.x, pC, nC, deye, shadow.r);
            fragColor = vec4(blurred, radii.y, 0.0, 1.0);
        }
    } else {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    }
}
