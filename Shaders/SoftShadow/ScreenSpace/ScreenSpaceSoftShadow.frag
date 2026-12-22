#version 450 core

uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform sampler2D hardShadowMap;
uniform mat4 lightMVP;
uniform mat4 MV;
uniform mat3 normalMatrix;
uniform float shadowIntensity;
uniform float fov;
uniform float zNear;
uniform float zFar;
uniform float filterThreshold;
uniform int kernelSize;
uniform int windowWidth;
uniform int windowHeight;
uniform int SSPCSS;
uniform int SSABSS;
uniform int SSSM;
uniform int SSRBSSM;

in vec2 f_texcoord;

layout(location = 0) out vec4 fragColor;

float crossBilateralWeight(vec2 neighborUV, vec3 centerPosEye, vec3 centerNormalEye, float centerEyeZ, out float planeDist,
                           out float nDot) {
    vec4 vN = texture(vertexMap, neighborUV);
    if (vN.w == 0.0) {
        planeDist = 1e6;
        nDot = 0.0;
        return 0.0;
    }
    vec4 nSample = texture(normalMap, neighborUV);
    vec3 pN = (MV * vN).xyz;
    vec3 nN = normalize(normalMatrix * nSample.xyz);
    if (!bool(nSample.w)) {
        nN = -nN;
    }
    planeDist = abs(dot(pN - centerPosEye, centerNormalEye));
    float depthSigma = max(0.02 * centerEyeZ, 0.5);
    nDot = max(dot(centerNormalEye, nN), 0.0);
    return exp(-0.5 * (planeDist * planeDist) / (depthSigma * depthSigma)) * step(0.7, nDot);
}

float crossBilateralVertical(vec3 pC, vec3 nC, float deye, vec2 compressedValues) {
    float radiusY = compressedValues.g;
    float minRadius = 0.5 / max(float(windowHeight), 1.0);
    if (radiusY <= minRadius) {
        return compressedValues.r;
    }

    int halfFilter = max((kernelSize - 1) / 2, 1);
    float stepY = radiusY / float(halfFilter);
    float sigmaSpace = max(radiusY / 2.5, 1e-5);
    float invTwoSigmaSq = 0.5 / (sigmaSpace * sigmaSpace);

    float sum = 0.0;
    float weightSum = 0.0;
    for (int i = -halfFilter; i <= halfFilter; i++) {
        float off = float(i) * stepY;
        vec2 uv = f_texcoord + vec2(0.0, off);
        float sh = texture(hardShadowMap, uv).r;
        if (sh > 0.0) {
            float planeDist = 0.0;
            float nDot = 0.0;
            float spatialW = exp(-off * off * invTwoSigmaSq);
            float rangeW = crossBilateralWeight(uv, pC, nC, deye, planeDist, nDot);
            float w = spatialW * rangeW;
            sum += w * sh;
            weightSum += w;
        }
    }

    return (weightSum > 1e-6) ? (sum / weightSum) : compressedValues.r;
}

float gaussianVerticalSSSM(vec3 pC, vec3 nC, float deye, vec4 compressedValues) {
    float radiusY = compressedValues.g;
    float minRadius = 0.5 / max(float(windowHeight), 1.0);
    if (radiusY <= minRadius) {
        return compressedValues.r;
    }

    float aspect = float(windowWidth) / max(float(windowHeight), 1.0);
    float radiusX = radiusY / aspect;
    int halfFilter = max((kernelSize - 1) / 2, 1);
    float stepY = radiusY / float(halfFilter);
    float stepX = radiusX / float(halfFilter);
    float sigmaY = max(radiusY / 2.5, 1e-5);
    float sigmaX = max(radiusX / 2.5, 1e-5);
    float invTwoSigmaYSq = 0.5 / (sigmaY * sigmaY);
    float invTwoSigmaXSq = 0.5 / (sigmaX * sigmaX);

    vec2 acc = vec2(0.0);
    for (int h = -halfFilter; h <= halfFilter; h++) {
        float offY = float(h) * stepY;
        vec2 uvY = f_texcoord + vec2(0.0, offY);
        vec4 shY = texture(hardShadowMap, uvY);
        float planeDist = 0.0;
        float nDot = 0.0;
        float rangeW = crossBilateralWeight(uvY, pC, nC, deye, planeDist, nDot);
        float wy = exp(-offY * offY * invTwoSigmaYSq);

        if (planeDist < max(filterThreshold, 0.5) && nDot > 0.7) {
            if (shY.r > 0.0) {
                acc += wy * shY.ba;
            }
        } else {
            for (int w = -halfFilter; w <= halfFilter; w++) {
                float offX = float(w) * stepX;
                vec2 uvXY = f_texcoord + vec2(offX, offY);
                float sh = texture(hardShadowMap, uvXY).r;
                if (sh > 0.0) {
                    float pd2 = 0.0;
                    float nd2 = 0.0;
                    float rw2 = crossBilateralWeight(uvXY, pC, nC, deye, pd2, nd2);
                    float w2d = exp(-(offX * offX * invTwoSigmaXSq + offY * offY * invTwoSigmaYSq)) * rw2;
                    acc.r += w2d * sh;
                    acc.g += w2d;
                }
            }
        }
    }

    return (acc.g > 1e-6) ? (acc.r / acc.g) : compressedValues.r;
}

void main() {
    vec4 compressed = texture(hardShadowMap, f_texcoord.xy);
    if (compressed.r <= 0.0) {
        fragColor = vec4(shadowIntensity, shadowIntensity, shadowIntensity, 1.0);
        return;
    }

    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.w == 0.0) {
        fragColor = vec4(compressed.r, compressed.r, compressed.r, 1.0);
        return;
    }

    vec4 nSample = texture(normalMap, f_texcoord);
    vec3 pC = (MV * vertex).xyz;
    vec3 nC = normalize(normalMatrix * nSample.xyz);
    if (!bool(nSample.w)) {
        nC = -nC;
    }
    float deye = max(-pC.z, zNear);

    float result = compressed.r;
    if (SSPCSS == 1 || SSABSS == 1 || SSRBSSM == 1) {
        result = crossBilateralVertical(pC, nC, deye, compressed.rg);
    } else if (SSSM == 1) {
        result = gaussianVerticalSSSM(pC, nC, deye, compressed);
    }

    fragColor = vec4(result, result, result, 1.0);
}
