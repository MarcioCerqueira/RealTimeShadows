#version 450 core

uniform sampler2D hardShadowMap;
uniform sampler2D shadowMap;
uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform mat4 lightMVP;
uniform mat4 MV;
uniform mat3 normalMatrix;
uniform float shadowIntensity;
uniform float fov;
uniform float zNear;
uniform float zFar;
uniform int blockerSearchSize;
uniform int lightSourceRadius;
uniform int shadowMapWidth;
uniform int shadowMapHeight;
uniform int windowWidth;
uniform int windowHeight;
uniform int SSPCSS;
uniform int SSSM;

in vec2 f_texcoord;

layout(location = 0) out vec4 fragColor;

float linearizeEyeDepth(float depth) {
    float zNdc = 2.0 * depth - 1.0;
    return (2.0 * zNear * zFar) / (zFar + zNear - zNdc * (zFar - zNear));
}

float computeBlockerSearchWidthUV(float receiverEyeZ) {
    float frustumWidthAtZ = 2.0 * receiverEyeZ * tan(radians(fov) * 0.5);
    return clamp(float(lightSourceRadius) / max(frustumWidthAtZ, 1e-4), 0.002, 0.15);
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

float computeAverageBlockerDepthBasedOnSSPCSS() {
    vec4 vC = texture(vertexMap, f_texcoord);
    if (vC.w == 0.0) {
        return 0.0;
    }
    vec4 nSample = texture(normalMap, f_texcoord);
    vec3 pC = (MV * vC).xyz;
    vec3 nC = normalize(normalMatrix * nSample.xyz);
    if (!bool(nSample.w)) {
        nC = -nC;
    }
    float deye = max(-pC.z, zNear);
    float aspect = float(windowWidth) / max(float(windowHeight), 1.0);
    float ry = computeBlockerSearchWidthUV(deye);
    float rx = ry / aspect;

    int halfFilter = max((blockerSearchSize - 1) / 2, 1);
    float stepX = rx / float(halfFilter);
    float sigmaSpace = max(rx / 2.5, 1e-5);
    float invTwoSigmaSq = 0.5 / (sigmaSpace * sigmaSpace);

    float weightedDepth = 0.0;
    float weightSum = 0.0;

    for (int i = -halfFilter; i <= halfFilter; i++) {
        float offset = float(i) * stepX;
        vec2 uv = f_texcoord + vec2(offset, 0.0);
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
        return 0.0;
    }
    return weightedDepth / weightSum;
}

vec2 computeAverageBlockerDepthBasedOnSSSM() {
    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.w == 0.0) {
        return vec2(0.0);
    }
    vec4 shadowCoord = lightMVP * vertex;
    vec4 normalizedShadowCoord = shadowCoord / shadowCoord.w;
    float receiverEyeZ = linearizeEyeDepth(normalizedShadowCoord.z);
    float searchWidthUV = computeBlockerSearchWidthUV(receiverEyeZ);
    int halfFilter = max((blockerSearchSize - 1) / 2, 1);
    float stepX = searchWidthUV / float(halfFilter);

    float sumEyeZ = 0.0;
    float count = 0.0;
    for (int i = -halfFilter; i <= halfFilter; i++) {
        float offset = float(i) * stepX;
        float distanceFromLight = texture(shadowMap, normalizedShadowCoord.xy + vec2(offset, 0.0)).z;
        if (normalizedShadowCoord.z > distanceFromLight) {
            sumEyeZ += linearizeEyeDepth(distanceFromLight);
            count += 1.0;
        }
    }

    return vec2(sumEyeZ, count);
}

void main() {
    vec3 shadow = texture(hardShadowMap, f_texcoord.xy).rgb;

    if (shadow.r > 0.0) {
        if (SSPCSS == 1) {
            float averageDepth = computeAverageBlockerDepthBasedOnSSPCSS();
            fragColor = vec4(shadow.r, averageDepth, 0.0, 1.0);
        } else if (SSSM == 1) {
            vec2 blockerSearchBuffer = computeAverageBlockerDepthBasedOnSSSM();
            fragColor = vec4(shadow.r, blockerSearchBuffer, 1.0);
        } else {
            fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        }
    } else {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    }
}
