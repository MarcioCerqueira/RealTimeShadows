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
uniform float zNear;
uniform float zFar;
uniform int lightSourceRadius;

in vec2 f_texcoord;

layout(location = 0) out vec4 fragOut0;
layout(location = 1) out vec4 fragOut1;

float linearizeEyeDepth(float depth) {
    float zNdc = 2.0 * depth - 1.0;
    return (2.0 * zNear * zFar) / (zFar + zNear - zNdc * (zFar - zNear));
}

float linearize(float depth) {
    return linearizeEyeDepth(depth) / zFar;
}

float computeBlockerSearchWidthUV(float receiverEyeZ) {
    float frustumWidthAtZ = 2.0 * receiverEyeZ * tan(radians(fov) * 0.5);
    return clamp(float(lightSourceRadius) / max(frustumWidthAtZ, 1e-4), 0.002, 0.15);
}

float computeAverageBlockerEyeDepthPCF(vec4 normalizedShadowCoord, float receiverEyeZ) {
    float sumEyeZ = 0.0;
    int numberOfBlockers = 0;
    float blockerSearchWidth = computeBlockerSearchWidthUV(receiverEyeZ);
    int halfFilter = max((blockerSearchSize - 1) / 2, 1);
    float uvStep = blockerSearchWidth / float(halfFilter);

    for (int h = -halfFilter; h <= halfFilter; h++) {
        for (int w = -halfFilter; w <= halfFilter; w++) {
            float distanceFromLight = texture(shadowMap, normalizedShadowCoord.xy + vec2(float(w), float(h)) * uvStep).z;
            if (normalizedShadowCoord.z > distanceFromLight) {
                sumEyeZ += linearizeEyeDepth(distanceFromLight);
                numberOfBlockers++;
            }
        }
    }

    if (numberOfBlockers == 0) {
        return -1.0;
    }
    return sumEyeZ / float(numberOfBlockers);
}

float computePenumbraWorld(float blockerEyeZ, float receiverEyeZ) {
    if (blockerEyeZ <= 0.0 || blockerEyeZ >= receiverEyeZ) {
        return 0.0;
    }
    return float(lightSourceRadius) * ((receiverEyeZ - blockerEyeZ) / blockerEyeZ);
}

void main() {
    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.w == 0.0) {
        discard;
    }

    vec2 stepSize = vec2(1.0 / float(width), 1.0 / float(height));
    vec2 center = f_texcoord;

    vec4 shadowCoord = lightMVP * vertex;
    vec4 normalizedLightCoord = shadowCoord / shadowCoord.w;

    vec4 currentFragment = texture(image, center);
    float penumbraWorld = 0.0;
    if (currentFragment.r <= shadowIntensity + 1e-4) {
        bool found = false;
        for (int y = -1; y <= 1 && !found; y++) {
            for (int x = -1; x <= 1 && !found; x++) {
                vec4 neighbourFragment = texture(image, center + vec2(float(x), float(y)) * stepSize);
                if (abs(currentFragment.r - neighbourFragment.r) > 1e-3 &&
                    abs(linearize(currentFragment.g) - linearize(neighbourFragment.g)) <= 0.0025 &&
                    neighbourFragment.b == 1.0) {
                    float receiverEyeZ = linearizeEyeDepth(normalizedLightCoord.z);
                    float blockerEyeZ = computeAverageBlockerEyeDepthPCF(normalizedLightCoord, receiverEyeZ);
                    if (blockerEyeZ > 0.0) {
                        penumbraWorld = computePenumbraWorld(blockerEyeZ, receiverEyeZ);
                    }
                    found = true;
                }
            }
        }
    }

    fragOut0 = vec4(currentFragment.rgb, penumbraWorld);
    fragOut1 = MV * vertex;
}
