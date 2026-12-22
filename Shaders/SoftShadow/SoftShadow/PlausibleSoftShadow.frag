#version 450 core

uniform sampler2D shadowMap;
uniform sampler2DShadow shadowMapCompare;
uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform sampler2D SATShadowMap;
uniform sampler2D hierarchicalShadowMap;

layout(std430, binding = 2) readonly buffer SatBuffer {
    dvec4 satData[];
};

uniform mat4 momentInverseRotationMatrix;
uniform mat4 MV;
uniform mat4 lightMVP;
uniform mat3 normalMatrix;
uniform vec4 momentTranslationVector;
uniform vec3 lightPosition;
uniform float shadowIntensity;
uniform float zNear;
uniform float zFar;
uniform float lightDepthMin;
uniform float lightDepthMax;
uniform float fov;
uniform int windowWidth;
uniform int windowHeight;
uniform int shadowMapWidth;
uniform int shadowMapHeight;
uniform int blockerSearchSize;
uniform int kernelSize;
uniform int lightSourceRadius;
uniform int PCSS;
uniform int SAVSM;
uniform int VSSM;
uniform int ESSM;
uniform int MSSM;
uniform int SAT;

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

const vec2 POISSON_32[32] = vec2[](
    vec2(-0.975402, -0.0711386), vec2(-0.920347, -0.41142),
    vec2(-0.883908, 0.217872), vec2(-0.884518, 0.568041),
    vec2(-0.811945, 0.90521), vec2(-0.792474, -0.779962),
    vec2(-0.614856, 0.386578), vec2(-0.580859, -0.208777),
    vec2(-0.53795, 0.716666), vec2(-0.515427, 0.0899991),
    vec2(-0.454634, -0.707938), vec2(-0.420942, 0.991272),
    vec2(-0.261147, 0.588488), vec2(-0.211219, 0.114841),
    vec2(-0.146336, -0.259194), vec2(-0.139439, -0.888668),
    vec2(0.0116886, 0.326395), vec2(0.0380566, 0.625477),
    vec2(0.0625935, -0.50853), vec2(0.125584, 0.0469069),
    vec2(0.169469, -0.997253), vec2(0.320597, 0.291055),
    vec2(0.359172, -0.633717), vec2(0.435713, -0.250832),
    vec2(0.507797, -0.916562), vec2(0.545763, 0.730216),
    vec2(0.56859, 0.11655), vec2(0.743156, -0.505173),
    vec2(0.736442, -0.189734), vec2(0.843562, 0.357036),
    vec2(0.865413, 0.763726), vec2(0.872005, -0.927)
);

const float kEssmC = 12.0;

float interleavedGradientNoise(vec2 screenPos) {
    return fract(52.9829189 * fract(dot(screenPos, vec2(0.06711056, 0.00583715))));
}

mat2 makeRotation2D(float angle) {
    float s = sin(angle);
    float c = cos(angle);
    return mat2(c, -s, s, c);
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
    }
    return 1.0;
}

float linearizeEyeDepth(float depth) {
    float zNdc = 2.0 * depth - 1.0;
    return (2.0 * zNear * zFar) / (zFar + zNear - zNdc * (zFar - zNear));
}

float linearizeLightTight(float depth) {
    float eyeZ = linearizeEyeDepth(depth);
    return clamp((eyeZ - lightDepthMin) / max(lightDepthMax - lightDepthMin, 1e-4), 0.0, 1.0);
}

float tightToEyeDepth(float tightZ) {
    return mix(lightDepthMin, lightDepthMax, clamp(tightZ, 0.0, 1.0));
}

float reduceLightBleeding(float pMax, float amount) {
    return clamp((pMax - amount) / (1.0 - amount), 0.0, 1.0);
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

dvec4 fetchSAT(int x, int y) {
    if (x < 0 || y < 0) {
        return dvec4(0.0);
    }
    int cx = min(x, shadowMapWidth - 1);
    int cy = min(y, shadowMapHeight - 1);
    return satData[cy * shadowMapWidth + cx];
}

dvec4 sampleSATCumulative(double tx, double ty) {
    double fx = floor(tx);
    double fy = floor(ty);
    int ix = int(fx);
    int iy = int(fy);
    double wx = tx - fx;
    double wy = ty - fy;

    dvec4 s00 = fetchSAT(ix - 1, iy - 1);
    dvec4 s10 = fetchSAT(ix, iy - 1);
    dvec4 s01 = fetchSAT(ix - 1, iy);
    dvec4 s11 = fetchSAT(ix, iy);
    dvec4 r0 = mix(s00, s10, wx);
    dvec4 r1 = mix(s01, s11, wx);
    return mix(r0, r1, wy);
}

vec4 sampleSATBox(vec2 centerUV, float halfWidthUV) {
    double hw = max(double(halfWidthUV), 0.5 / double(shadowMapWidth));
    double x0 = clamp((double(centerUV.x) - hw) * double(shadowMapWidth), 0.0, double(shadowMapWidth));
    double x1 = clamp((double(centerUV.x) + hw) * double(shadowMapWidth), 0.0, double(shadowMapWidth));
    double y0 = clamp((double(centerUV.y) - hw) * double(shadowMapHeight), 0.0, double(shadowMapHeight));
    double y1 = clamp((double(centerUV.y) + hw) * double(shadowMapHeight), 0.0, double(shadowMapHeight));
    double area = max((x1 - x0) * (y1 - y0), 1e-6);
    dvec4 sum = sampleSATCumulative(x1, y1) - sampleSATCumulative(x0, y1) - sampleSATCumulative(x1, y0) +
                sampleSATCumulative(x0, y0);
    return vec4(sum / area);
}

vec4 sampleMomentsFallback(vec2 centerUV, float halfWidthUV, int tapCount) {
    int halfFilter = max((tapCount - 1) / 2, 1);
    float uvStep = halfWidthUV / float(halfFilter);
    vec4 sum = vec4(0.0);
    int count = 0;
    for (int h = -halfFilter; h <= halfFilter; h++) {
        for (int w = -halfFilter; w <= halfFilter; w++) {
            sum += texture(SATShadowMap, centerUV + vec2(float(w), float(h)) * uvStep);
            count++;
        }
    }
    return sum / float(max(count, 1));
}

vec4 queryMoments(vec2 centerUV, float halfWidthUV, int fallbackTapCount) {
    if (SAT == 1) {
        return sampleSATBox(centerUV, halfWidthUV);
    }
    return sampleMomentsFallback(centerUV, halfWidthUV, fallbackTapCount);
}

float computeBlockerSearchWidthUV(float receiverEyeZ) {
    float frustumWidthAtZ = 2.0 * receiverEyeZ * tan(radians(fov) * 0.5);
    return clamp(float(lightSourceRadius) / max(frustumWidthAtZ, 1e-4), 0.002, 0.15);
}

float computePenumbraUV(float blockerEyeZ, float receiverEyeZ) {
    if (blockerEyeZ <= 0.0 || blockerEyeZ >= receiverEyeZ) {
        return 0.0;
    }
    float wWorld = float(lightSourceRadius) * ((receiverEyeZ - blockerEyeZ) / blockerEyeZ);
    float frustumWidthAtZ = 2.0 * receiverEyeZ * tan(radians(fov) * 0.5);
    return clamp(wWorld / max(frustumWidthAtZ, 1e-4), 0.0, 0.15);
}

vec3 computeMomentDepthsFromMSM(vec4 moments, float receiverTightZ) {
    vec3 z, c, d;
    float bias = 0.00003;
    vec4 b = momentInverseRotationMatrix * (moments - momentTranslationVector);
    b = (1.0 - bias) * b + bias * vec4(0.5);

    z.x = receiverTightZ - 0.0005;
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
        return vec3(z.x, 1.0, 1.0);
    }

    float p = c.y / c.z;
    float q = c.x / c.z;
    float D = ((p * p) / 4.0) - q;
    float r = sqrt(max(D, 0.0));
    z.y = -(p / 2.0) - r;
    z.z = -(p / 2.0) + r;

    return z;
}

vec3 computeWeightsFromMSM(vec4 moments, vec3 z) {
    float bias = 0.00003;
    vec4 b = momentInverseRotationMatrix * (moments - momentTranslationVector);
    b = (1.0 - bias) * b + bias * vec4(0.5);

    float denomX = (z.x - z.y) * (z.x - z.z);
    float denomY = (z.z - z.y) * (z.x - z.y);
    if (abs(denomX) < 1e-7 || abs(denomY) < 1e-7) {
        return vec3(1.0, 0.0, 0.0);
    }

    vec3 w;
    w.x = (z.y * z.z - b.x * (z.y + z.z) + b.y) / denomX;
    w.y = (z.x * z.z - b.x * (z.x + z.z) + b.y) / denomY;
    w.z = 1.0 - w.x - w.y;
    return w;
}

float computeShadowIntensityFromMSM(vec4 moments, vec3 z) {
    float bias = 0.00003;
    vec4 b = momentInverseRotationMatrix * (moments - momentTranslationVector);
    b = (1.0 - bias) * b + bias * vec4(0.5);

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
    return mix(shadowIntensity, 1.0, reduceLightBleeding(vis, 0.05));
}

float computeAverageBlockerEyeDepthPCF(vec4 normalizedShadowCoord, float receiverEyeZ, mat2 rot) {
    float searchWidthUV = computeBlockerSearchWidthUV(receiverEyeZ);
    float sumEyeZ = 0.0;
    int numBlockers = 0;

    for (int i = 0; i < 16; i++) {
        vec2 offset = (rot * POISSON_16[i]) * searchWidthUV;
        float sampleDepth = texture(shadowMap, normalizedShadowCoord.xy + offset).z;
        if (normalizedShadowCoord.z > sampleDepth) {
            sumEyeZ += linearizeEyeDepth(sampleDepth);
            numBlockers++;
        }
    }

    if (numBlockers == 0) {
        return -1.0;
    }
    return sumEyeZ / float(numBlockers);
}

float computeAverageBlockerEyeDepthVSM(vec4 normalizedShadowCoord, float receiverEyeZ, float minOccluderDepth) {
    float searchWidthUV = computeBlockerSearchWidthUV(receiverEyeZ);
    float receiverTightZ = linearizeLightTight(normalizedShadowCoord.z);
    float minTightZ = linearizeLightTight(minOccluderDepth);
    vec2 moments = queryMoments(normalizedShadowCoord.xy, searchWidthUV, blockerSearchSize).xy;

    float probLit = chebyshevUpperBound(moments, receiverTightZ, 1e-5, 0.0);
    if (probLit >= 0.99) {
        return -1.0;
    }
    float zOccTight = clamp((moments.x - probLit * receiverTightZ) / max(1.0 - probLit, 1e-4), minTightZ, receiverTightZ);
    return tightToEyeDepth(zOccTight);
}

float computeAverageBlockerEyeDepthESM(vec4 normalizedShadowCoord, float receiverEyeZ) {
    float searchWidthUV = computeBlockerSearchWidthUV(receiverEyeZ);
    float receiverTightZ = linearizeLightTight(normalizedShadowCoord.z);
    vec4 sat = queryMoments(normalizedShadowCoord.xy, searchWidthUV, blockerSearchSize);

    float tNeg = -exp(-kEssmC * receiverTightZ);
    float probLit = chebyshevUpperBound(sat.xy, tNeg, 1e-5 * tNeg * tNeg, 0.0);
    if (probLit >= 0.98) {
        return -1.0;
    }
    float weightSum = max(-sat.x, 1e-12);
    float zOccTight = clamp(sat.z / weightSum, 0.0, receiverTightZ);
    return tightToEyeDepth(zOccTight);
}

float computeAverageBlockerEyeDepthMSM(vec4 normalizedShadowCoord, float receiverEyeZ) {
    float searchWidthUV = computeBlockerSearchWidthUV(receiverEyeZ);
    float receiverTightZ = linearizeLightTight(normalizedShadowCoord.z);
    vec4 moments = queryMoments(normalizedShadowCoord.xy, searchWidthUV, blockerSearchSize);

    vec3 depths = computeMomentDepthsFromMSM(moments, receiverTightZ);
    vec3 weights = computeWeightsFromMSM(moments, depths);

    float blockerSum = 0.0;
    float weightSum = 0.0;
    if (depths.y < depths.x && weights.y > 0.0) {
        blockerSum += weights.y * clamp(depths.y, 0.0, 1.0);
        weightSum += weights.y;
    }
    if (depths.z < depths.x && weights.z > 0.0) {
        blockerSum += weights.z * clamp(depths.z, 0.0, 1.0);
        weightSum += weights.z;
    }

    if (weightSum < 0.01) {
        return -1.0;
    }
    float zOccTight = clamp(blockerSum / weightSum, 0.0, receiverTightZ);
    return tightToEyeDepth(zOccTight);
}

float PCF(float penumbraWidthUV, vec4 normalizedShadowCoord, mat2 rot) {
    float minRadius = 0.5 / float(shadowMapWidth);
    if (penumbraWidthUV <= minRadius) {
        float vis = texture(shadowMapCompare, vec3(normalizedShadowCoord.xy, normalizedShadowCoord.z));
        return mix(shadowIntensity, 1.0, vis);
    }

    float illumination = 0.0;
    for (int i = 0; i < 32; i++) {
        vec2 offset = (rot * POISSON_32[i]) * penumbraWidthUV;
        illumination += texture(shadowMapCompare, vec3(normalizedShadowCoord.xy + offset, normalizedShadowCoord.z));
    }
    return mix(shadowIntensity, 1.0, illumination / 32.0);
}

float VSM(float penumbraWidthUV, vec4 normalizedShadowCoord, float bleedReduction) {
    float receiverTightZ = linearizeLightTight(normalizedShadowCoord.z);
    vec2 moments = queryMoments(normalizedShadowCoord.xy, penumbraWidthUV, kernelSize).xy;
    float p = chebyshevUpperBound(moments, receiverTightZ, 1e-5, bleedReduction);
    return mix(shadowIntensity, 1.0, p);
}

float ESM(float penumbraWidthUV, vec4 normalizedShadowCoord) {
    vec4 sat = queryMoments(normalizedShadowCoord.xy, penumbraWidthUV, kernelSize);
    float receiverTightZ = linearizeLightTight(normalizedShadowCoord.z);
    float tNeg = -exp(-kEssmC * receiverTightZ);
    float pNeg = chebyshevUpperBound(sat.xy, tNeg, 1e-5 * tNeg * tNeg, 0.05);
    float visPos = clamp(exp(-kEssmC * (receiverTightZ - 1.0)) * sat.w, 0.0, 1.0);
    float vis = min(pNeg, visPos);
    return mix(shadowIntensity, 1.0, vis);
}

float MSM(float penumbraWidthUV, vec4 normalizedShadowCoord) {
    vec4 moments = queryMoments(normalizedShadowCoord.xy, penumbraWidthUV, kernelSize);
    float receiverTightZ = linearizeLightTight(normalizedShadowCoord.z);
    vec3 depths = computeMomentDepthsFromMSM(moments, receiverTightZ);
    return computeShadowIntensityFromMSM(moments, depths);
}

float computeVisibilityFromHSM(vec4 normalizedShadowCoord, float searchHalfWidthUV, out float outMinD) {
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

    outMinD = minD;
    if (normalizedShadowCoord.z <= minD) {
        return 1.0;
    }
    if (normalizedShadowCoord.z > maxD) {
        return shadowIntensity;
    }
    return 0.555;
}

float percentageCloserSoftShadows(vec4 normalizedShadowCoord) {
    float angle = interleavedGradientNoise(gl_FragCoord.xy) * 6.2831853;
    mat2 rot = makeRotation2D(angle);
    float receiverEyeZ = linearizeEyeDepth(normalizedShadowCoord.z);
    float blockerEyeZ = computeAverageBlockerEyeDepthPCF(normalizedShadowCoord, receiverEyeZ, rot);
    if (blockerEyeZ < 0.0) {
        return 1.0;
    }
    float penumbraUV = computePenumbraUV(blockerEyeZ, receiverEyeZ);
    return PCF(penumbraUV, normalizedShadowCoord, rot);
}

float summedAreaVarianceShadowMapping(vec4 normalizedShadowCoord) {
    float angle = interleavedGradientNoise(gl_FragCoord.xy) * 6.2831853;
    mat2 rot = makeRotation2D(angle);
    float receiverEyeZ = linearizeEyeDepth(normalizedShadowCoord.z);
    float blockerEyeZ = computeAverageBlockerEyeDepthPCF(normalizedShadowCoord, receiverEyeZ, rot);
    if (blockerEyeZ < 0.0) {
        return 1.0;
    }
    float penumbraUV = computePenumbraUV(blockerEyeZ, receiverEyeZ);
    return VSM(penumbraUV, normalizedShadowCoord, 0.2);
}

float varianceSoftShadowMapping(vec4 normalizedShadowCoord) {
    float receiverEyeZ = linearizeEyeDepth(normalizedShadowCoord.z);
    float searchWidthUV = computeBlockerSearchWidthUV(receiverEyeZ);
    float minD = 0.0;
    float visibility = computeVisibilityFromHSM(normalizedShadowCoord, searchWidthUV, minD);
    if (visibility == shadowIntensity || visibility == 1.0) {
        return visibility;
    }

    float blockerEyeZ = computeAverageBlockerEyeDepthVSM(normalizedShadowCoord, receiverEyeZ, minD);
    if (blockerEyeZ < 0.0) {
        return 1.0;
    }
    float penumbraUV = computePenumbraUV(blockerEyeZ, receiverEyeZ);
    return VSM(penumbraUV, normalizedShadowCoord, 0.2);
}

float exponentialSoftShadowMapping(vec4 normalizedShadowCoord) {
    float receiverEyeZ = linearizeEyeDepth(normalizedShadowCoord.z);
    float blockerEyeZ = computeAverageBlockerEyeDepthESM(normalizedShadowCoord, receiverEyeZ);
    if (blockerEyeZ < 0.0) {
        return 1.0;
    }
    float penumbraUV = computePenumbraUV(blockerEyeZ, receiverEyeZ);
    return ESM(penumbraUV, normalizedShadowCoord);
}

float momentSoftShadowMapping(vec4 normalizedShadowCoord) {
    float receiverEyeZ = linearizeEyeDepth(normalizedShadowCoord.z);
    float blockerEyeZ = computeAverageBlockerEyeDepthMSM(normalizedShadowCoord, receiverEyeZ);
    if (blockerEyeZ < 0.0) {
        return 1.0;
    }
    float penumbraUV = computePenumbraUV(blockerEyeZ, receiverEyeZ);
    return MSM(penumbraUV, normalizedShadowCoord);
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
        if (PCSS == 1) {
            shadow = percentageCloserSoftShadows(normalizedShadowCoord);
        } else if (SAVSM == 1) {
            shadow = summedAreaVarianceShadowMapping(normalizedShadowCoord);
        } else if (VSSM == 1) {
            shadow = varianceSoftShadowMapping(normalizedShadowCoord);
        } else if (ESSM == 1) {
            shadow = exponentialSoftShadowMapping(normalizedShadowCoord);
        } else if (MSSM == 1) {
            shadow = momentSoftShadowMapping(normalizedShadowCoord);
        }
    }

    fragColor = vec4(shadow, 0.0, 0.0, 1.0);
}
