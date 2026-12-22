#version 450 core

uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform sampler2D hardShadowMap;
uniform mat4 MV;
uniform mat4 lightMVP;
uniform mat3 normalMatrix;
uniform float shadowIntensity;
uniform float fov;
uniform float zNear;
uniform float zFar;
uniform int blockerSearchSize;
uniform int lightSourceRadius;
uniform int windowWidth;
uniform int windowHeight;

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

float computePenumbraWorld(float blockerEyeZ, float receiverEyeZ) {
    if (blockerEyeZ <= 0.0 || blockerEyeZ >= receiverEyeZ) {
        return 0.0;
    }
    return float(lightSourceRadius) * ((receiverEyeZ - blockerEyeZ) / blockerEyeZ);
}

float estimateBlockerEyeZScreenSpace(vec3 pC, vec3 nC, float deye, float fallbackBlocker) {
    float aspect = float(windowWidth) / max(float(windowHeight), 1.0);
    float ry = clamp(float(lightSourceRadius) / max(2.0 * deye * tan(radians(fov) * 0.5), 1e-4), 0.002, 0.15);
    float rx = ry / aspect;
    int halfFilter = max((blockerSearchSize - 1) / 2, 1);
    vec2 stepUV = vec2(rx / float(halfFilter), ry / float(halfFilter));
    float depthSigma = max(0.02 * deye, 0.5);

    float sumBlocker = 0.0;
    float weightSum = 0.0;

    for (int h = -halfFilter; h <= halfFilter; h++) {
        for (int w = -halfFilter; w <= halfFilter; w++) {
            vec2 uv = f_texcoord + vec2(float(w), float(h)) * stepUV;
            vec4 sh = texture(hardShadowMap, uv);
            if (sh.a > 0.0) {
                vec4 vN = texture(vertexMap, uv);
                if (vN.w == 0.0) {
                    continue;
                }
                vec4 nSample = texture(normalMap, uv);
                vec3 pN = (MV * vN).xyz;
                vec3 nN = normalize(normalMatrix * nSample.xyz);
                if (!bool(nSample.w)) {
                    nN = -nN;
                }
                float planeDist = abs(dot(pN - pC, nC));
                float nDot = max(dot(nC, nN), 0.0);
                if (nDot > 0.7) {
                    float weight = exp(-0.5 * (planeDist * planeDist) / (depthSigma * depthSigma));
                    sumBlocker += weight * sh.a;
                    weightSum += weight;
                }
            }
        }
    }

    if (weightSum > 1e-6) {
        return sumBlocker / weightSum;
    }
    return fallbackBlocker;
}

void main() {
    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.w == 0.0) {
        discard;
    }

    vec2 stepSize = vec2(1.0 / float(windowWidth), 1.0 / float(windowHeight));
    vec4 currentFragment = texture(hardShadowMap, f_texcoord);
    float penumbraWorld = 0.0;

    if (currentFragment.r <= shadowIntensity + 1e-4) {
        bool found = false;
        for (int y = -1; y <= 1 && !found; y++) {
            for (int x = -1; x <= 1 && !found; x++) {
                vec4 neighbour = texture(hardShadowMap, f_texcoord + vec2(float(x), float(y)) * stepSize);
                if (abs(currentFragment.r - neighbour.r) > 1e-3 &&
                    abs(linearize(currentFragment.g) - linearize(neighbour.g)) <= 0.0025 && neighbour.b == 1.0) {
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
                    float blockerEyeZ = estimateBlockerEyeZScreenSpace(pC, nC, deye, currentFragment.a);
                    penumbraWorld = computePenumbraWorld(blockerEyeZ, receiverEyeZ);
                    found = true;
                }
            }
        }
    }

    fragOut0 = vec4(currentFragment.rgb, penumbraWorld);
    fragOut1 = MV * vertex;
}
