#version 450 core

uniform sampler2D image;
uniform sampler2D shadowMap;
uniform sampler2D vertexMap;
uniform mat4 MV;
uniform mat4 MVP;
uniform mat4 lightMVP;
uniform float shadowIntensity;
uniform float fov;
uniform int width;
uniform int height;
uniform int shadowMapWidth;
uniform int shadowMapHeight;
uniform int blockerSearchSize;
uniform int zNear;
uniform int zFar;
uniform int lightSourceRadius;

in vec2 f_texcoord;

layout(location = 0) out vec4 fragOut0;
layout(location = 1) out vec4 fragOut1;

float computeAverageBlockerDepthBasedOnPCF(vec4 normalizedShadowCoord) {
    float averageDepth = 0.0;
    int numberOfBlockers = 0;
    float tempLightSourceRadius = (lightSourceRadius > 5) ? float(lightSourceRadius) : 24.0;
    float blockerSearchWidth = tempLightSourceRadius / float(shadowMapWidth);
    int halfFilter = (blockerSearchSize - 1) / 2;
    float invHalf = (halfFilter > 0) ? (blockerSearchWidth / float(halfFilter)) : 0.0;

    for (int h = -halfFilter; h <= halfFilter; h++) {
        for (int w = -halfFilter; w <= halfFilter; w++) {
            float distanceFromLight = texture(shadowMap, normalizedShadowCoord.xy + vec2(float(w), float(h)) * invHalf).z;
            if (normalizedShadowCoord.z > distanceFromLight) {
                averageDepth += distanceFromLight;
                numberOfBlockers++;
            }
        }
    }

    if (numberOfBlockers == 0) {
        return 1.0;
    } else {
        return averageDepth / float(numberOfBlockers);
    }
}

float computePenumbraWidth(float averageDepth, float distanceToLight) {
    if (averageDepth < 0.99) {
        return 0.0;
    }

    float penumbraWidth = ((distanceToLight - averageDepth) / averageDepth) * float(lightSourceRadius);
    return penumbraWidth / distanceToLight;
}

float linearize(float depth) {
    float n = float(zNear);
    float f = float(zFar);
    return (2.0 * n) / (f + n - depth * (f - n));
}

void main() {
    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.x == 0.0) {
        discard;
    }

    vec2 stepSize = vec2(1.0 / float(width), 1.0 / float(height));
    vec2 center = f_texcoord;

    vec4 shadowCoord = lightMVP * vertex;
    vec4 normalizedLightCoord = shadowCoord / shadowCoord.w;

    vec4 currentFragment = texture(image, center);
    float penumbraWidth = 0.0;
    if (currentFragment.r == shadowIntensity) {
        bool found = false;
        for (int y = -1; y <= 1 && !found; y++) {
            for (int x = -1; x <= 1 && !found; x++) {
                vec4 neighbourFragment = texture(image, center + vec2(float(x), float(y)) * stepSize);
                if (currentFragment.r != neighbourFragment.r &&
                    abs(linearize(currentFragment.g) - linearize(neighbourFragment.g)) <= 0.0025 &&
                    neighbourFragment.b == 1.0) {
                    float averageDepth = computeAverageBlockerDepthBasedOnPCF(normalizedLightCoord);
                    penumbraWidth = computePenumbraWidth(averageDepth, normalizedLightCoord.z);
                    found = true;
                }
            }
        }
    }

    vec4 position = MVP * vertex;

    fragOut0 = vec4(currentFragment.rgb, penumbraWidth);
    fragOut1 = position;
}
