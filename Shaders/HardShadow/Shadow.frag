#version 450 core

uniform sampler2D shadowMap;
uniform sampler2DShadow shadowMapCompare;
uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform mat4 MV;
uniform mat4 lightMV;
uniform mat4 lightP;
uniform mat4 mQuantization;
uniform mat4 mQuantizationInverse;
uniform mat4 lightMVPInv;
uniform mat3 normalMatrix;
uniform vec4 tQuantization;
uniform vec3 lightPosition;
uniform vec3 cameraPosition;
uniform float shadowIntensity;
uniform float zNear;
uniform float zFar;
uniform float lightDepthMin;
uniform float lightDepthMax;
uniform int shadowMapWidth;
uniform int shadowMapHeight;
uniform int bilinearPCF;
uniform int tricubicPCF;
uniform int VSM;
uniform int ESM;
uniform int EVSM;
uniform int MSM;
uniform int naive;
uniform int kernelOrder;
uniform int penumbraSize;
uniform mat4 MVP;
uniform mat4 lightMVP;

in vec2 f_texcoord;

layout(location = 0) out vec4 fragColor;

float linearizeLightTight(float depth) {
    float zNdc = 2.0 * depth - 1.0;
    float eyeZ = (2.0 * zNear * zFar) / (zFar + zNear - zNdc * (zFar - zNear));
    return clamp((eyeZ - lightDepthMin) / max(lightDepthMax - lightDepthMin, 1e-4), 0.0, 1.0);
}

float reduceLightBleeding(float pMax, float amount) {
    return clamp((pMax - amount) / (1.0 - amount), 0.0, 1.0);
}

vec4 cubic(float v) {
    vec4 n = vec4(1.0, 2.0, 3.0, 4.0) - v;
    vec4 s = n * n * n;
    float x = s.x;
    float y = s.y - 4.0 * s.x;
    float z = s.z - 4.0 * s.y + 6.0 * s.x;
    float w = 6.0 - x - y - z;
    return vec4(x, y, z, w) * (1.0 / 6.0);
}

float textureBicubicPCF(sampler2DShadow samplerTex, vec3 shadowCoord) {
    vec2 texSize = vec2(textureSize(samplerTex, 0));
    vec2 invTexSize = 1.0 / texSize;

    vec2 texCoords = shadowCoord.xy * texSize - 0.5;
    vec2 fxy = fract(texCoords);
    texCoords -= fxy;

    vec4 xcubic = cubic(fxy.x);
    vec4 ycubic = cubic(fxy.y);

    vec4 c = texCoords.xxyy + vec2(-0.5, +1.5).xyxy;
    vec4 s = vec4(xcubic.xz + xcubic.yw, ycubic.xz + ycubic.yw);
    vec4 offset = c + vec4(xcubic.yw, ycubic.yw) / s;
    offset *= invTexSize.xxyy;

    float sample0 = texture(samplerTex, vec3(offset.xz, shadowCoord.z));
    float sample1 = texture(samplerTex, vec3(offset.yz, shadowCoord.z));
    float sample2 = texture(samplerTex, vec3(offset.xw, shadowCoord.z));
    float sample3 = texture(samplerTex, vec3(offset.yw, shadowCoord.z));

    float sx = s.x / (s.x + s.y);
    float sy = s.z / (s.z + s.w);

    return mix(mix(sample3, sample2, sx), mix(sample1, sample0, sx), sy);
}

float PCF(vec3 normalizedShadowCoord) {
    float incrWidth = 1.0 / float(shadowMapWidth);
    float incrHeight = 1.0 / float(shadowMapHeight);
    float illuminationCount = 0.0;
    int halfR = max(kernelOrder / 2, 1);
    float stepTexels = float(max(penumbraSize, 1)) / float(halfR);
    int count = 0;

    for (int h = -halfR; h <= halfR; h++) {
        for (int w = -halfR; w <= halfR; w++) {
            vec2 uv =
                normalizedShadowCoord.st + vec2(float(w) * stepTexels * incrWidth, float(h) * stepTexels * incrHeight);
            float vis = (tricubicPCF == 1) ? textureBicubicPCF(shadowMapCompare, vec3(uv, normalizedShadowCoord.z))
                                           : texture(shadowMapCompare, vec3(uv, normalizedShadowCoord.z));
            illuminationCount += mix(shadowIntensity, 1.0, vis);
            count++;
        }
    }

    return illuminationCount / float(max(count, 1));
}

float chebyshevUpperBound(vec2 moments, float t, float minVariance, float bleedReduction) {
    if (t <= moments.x) {
        return 1.0;
    }

    float variance = max(moments.y - (moments.x * moments.x), minVariance);
    float d = t - moments.x;
    float pMax = variance / (variance + d * d);
    return reduceLightBleeding(pMax, bleedReduction);
}

float varianceShadowMapping(vec3 normalizedShadowCoord) {
    vec2 moments = texture(shadowMap, normalizedShadowCoord.st).xy;
    float linZ = linearizeLightTight(normalizedShadowCoord.z);
    float p = chebyshevUpperBound(moments, linZ, 1e-5, 0.2);
    return mix(shadowIntensity, 1.0, p);
}

float exponentialShadowMapping(vec3 normalizedShadowCoord) {
    float c = 80.0;
    float filteredCD = texture(shadowMap, normalizedShadowCoord.st).x;
    float linZ = linearizeLightTight(normalizedShadowCoord.z);
    float vis = clamp(exp(filteredCD - c * linZ), 0.0, 1.0);
    return mix(shadowIntensity, 1.0, vis);
}

float exponentialVarianceShadowMapping(vec3 normalizedShadowCoord) {
    float linZ = linearizeLightTight(normalizedShadowCoord.z);
    float zWarp = 2.0 * linZ - 1.0;
    float wPos = exp(40.0 * zWarp);
    float wNeg = -exp(-40.0 * zWarp);

    vec4 moments = texture(shadowMap, normalizedShadowCoord.st);
    vec2 depthScale = 0.0001 * vec2(40.0, 40.0) * vec2(wPos, wNeg);
    vec2 minVar = depthScale * depthScale;

    float pPos = chebyshevUpperBound(moments.xy, wPos, minVar.x, 0.1);
    float pNeg = chebyshevUpperBound(moments.zw, wNeg, minVar.y, 0.1);
    return mix(shadowIntensity, 1.0, min(pPos, pNeg));
}

float hamburger4MSM(vec3 normalizedShadowCoord) {
    vec3 z, c, d;
    vec4 b = texture(shadowMap, normalizedShadowCoord.st);
    b = mQuantizationInverse * (b - tQuantization);
    float bias = 0.00003;

    z.x = linearizeLightTight(normalizedShadowCoord.z) - 0.0005;
    b = (1.0 - bias) * b + bias * vec4(0.5, 0.5, 0.5, 0.5);
    d = vec3(1.0, z.x, z.x * z.x);

    float L10 = b.x;
    float L20 = b.y;
    float D11 = max(b.y - L10 * L10, 1e-7);
    float L21 = (b.z - L20 * L10) / D11;
    float D22 = max(b.w - L20 * L20 - L21 * L21 * D11, 1e-7);

    float y0 = d.x;
    float y1 = d.y - L10 * y0;
    float y2 = d.z - L20 * y0 - L21 * y1;

    y1 /= D11;
    y2 /= D22;

    c.z = y2;
    c.y = y1 - L21 * c.z;
    c.x = y0 - L10 * c.y - L20 * c.z;

    if (abs(c.z) < 1e-7) {
        return 1.0;
    }

    float p = c.y / c.z;
    float q = c.x / c.z;
    float D = ((p * p) / 4.0) - q;
    float r = sqrt(max(D, 0.0));
    z.y = -(p / 2.0) - r;
    z.z = -(p / 2.0) + r;

    float vis = 1.0;
    if (z.x <= z.y) {
        vis = 1.0;
    } else if (z.x <= z.z) {
        float denom = (z.z - z.y) * (z.x - z.y);
        float num = z.x * z.z - b.x * (z.x + z.z) + b.y;
        vis = (abs(denom) > 1e-7) ? (1.0 - clamp(num / denom, 0.0, 1.0)) : 1.0;
    } else {
        float denom = (z.x - z.y) * (z.x - z.z);
        float num = z.y * z.z - b.x * (z.y + z.z) + b.y;
        vis = (abs(denom) > 1e-7) ? clamp(num / denom, 0.0, 1.0) : 1.0;
    }

    vis = reduceLightBleeding(vis, 0.05);
    return mix(shadowIntensity, 1.0, vis);
}

float computePreEvaluationBasedOnNormalOrientation(vec4 vertex, vec4 normal) {
    vertex = MV * vertex;
    normal.xyz = normalize(normalMatrix * normal.xyz);

    vec3 L = normalize(lightPosition.xyz - vertex.xyz);

    if (!bool(normal.w)) {
        normal.xyz *= -1.0;
    }

    if (max(dot(normal.xyz, L), 0.0) == 0.0) {
        return shadowIntensity;
    } else {
        return 1.0;
    }
}

void main() {
    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.w == 0.0) {
        discard;
    }

    vec4 normal = texture(normalMap, f_texcoord);
    vec4 shadowCoord = lightMVP * vertex;
    vec4 normalizedShadowCoord = shadowCoord / shadowCoord.w;
    float shadow = computePreEvaluationBasedOnNormalOrientation(vertex, normal);

    if (shadowCoord.w > 0.0 && shadow == 1.0) {
        if (naive == 1) {
            float distanceFromLight = texture(shadowMap, normalizedShadowCoord.st).z;
            shadow = (normalizedShadowCoord.z <= distanceFromLight) ? 1.0 : shadowIntensity;
        } else if (VSM == 1) {
            shadow = varianceShadowMapping(normalizedShadowCoord.xyz);
        } else if (ESM == 1) {
            shadow = exponentialShadowMapping(normalizedShadowCoord.xyz);
        } else if (EVSM == 1) {
            shadow = exponentialVarianceShadowMapping(normalizedShadowCoord.xyz);
        } else if (MSM == 1) {
            shadow = hamburger4MSM(normalizedShadowCoord.xyz);
        } else {
            shadow = PCF(normalizedShadowCoord.xyz);
        }
    }

    fragColor = vec4(shadow, 0.0, 0.0, 1.0);
}
