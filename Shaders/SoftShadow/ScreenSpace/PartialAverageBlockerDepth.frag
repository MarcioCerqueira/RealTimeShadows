#version 450 core

uniform sampler2D hardShadowMap;
uniform sampler2D shadowMap;
uniform sampler2D vertexMap;
uniform mat4 lightMVP;
uniform float shadowIntensity;
uniform float sigmaColor;
uniform float sigmaSpace;
uniform int kernelSize;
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

float computeAverageBlockerDepthBasedOnSSPCSS() {
    float averageDepth = 0.0;
    float numberOfBlockers = 0.0;
    vec2 blockerSearch = vec2(float(lightSourceRadius)) / vec2(float(windowWidth), float(windowHeight));
    vec2 stepSize = 2.0 * blockerSearch / float(blockerSearchSize);

    float value = texture(hardShadowMap, f_texcoord.xy).g;
    float invSigmaColor = 0.5 / (sigmaColor * sigmaColor);
    float invSigmaSpace = 0.5 / (sigmaSpace * sigmaSpace);

    for (float w = -blockerSearch.x; w <= blockerSearch.x; w += stepSize.x) {
        vec2 shadow = texture(hardShadowMap, f_texcoord.xy + vec2(w, 0.0)).rg;

        if (shadow.r == shadowIntensity) {
            float space = w * w;
            float color = (value - shadow.g) * (value - shadow.g);
            float weight = exp(-(space * invSigmaSpace + color * invSigmaColor));
            averageDepth += weight * shadow.g;
            numberOfBlockers += weight;
        }
    }

    if (numberOfBlockers == 0.0) {
        return 1.0;
    } else {
        return averageDepth / numberOfBlockers;
    }
}

vec2 computeAverageBlockerDepthBasedOnSSSM() {
    float averageDepth = 0.0;
    float numberOfBlockers = 0.0;
    vec2 blockerSearch = vec2(float(lightSourceRadius)) / vec2(float(shadowMapWidth), float(shadowMapHeight));
    vec2 stepSize = 2.0 * blockerSearch / float(blockerSearchSize);
    vec4 vertex = texture(vertexMap, f_texcoord);
    vec4 shadowCoord = lightMVP * vertex;
    vec4 normalizedShadowCoord = shadowCoord / shadowCoord.w;

    for (float w = -blockerSearch.x; w <= blockerSearch.x; w += stepSize.x) {
        float distanceFromLight = texture(shadowMap, normalizedShadowCoord.xy + vec2(w, 0.0)).z;
        if (normalizedShadowCoord.z > distanceFromLight) {
            averageDepth += distanceFromLight;
            numberOfBlockers += 1.0;
        }
    }

    return vec2(averageDepth, numberOfBlockers);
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
