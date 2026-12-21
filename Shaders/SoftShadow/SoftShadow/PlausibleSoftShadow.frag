#version 450 core

uniform sampler2D shadowMap;
uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform sampler2D SATShadowMap;
uniform sampler2D hierarchicalShadowMap;
uniform mat4 momentInverseRotationMatrix;
uniform mat4 MV;
uniform mat4 lightMVP;
uniform mat3 normalMatrix;
uniform vec4 momentTranslationVector;
uniform vec3 lightPosition;
uniform float shadowIntensity;
uniform float accFactor;
uniform int zNear;
uniform int zFar;
uniform int windowWidth;
uniform int windowHeight;
uniform int shadowMapWidth;
uniform int shadowMapHeight;
uniform int useTextureForColoring;
uniform int useMeshColor;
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

float linearize(float depth) {
    float n = float(zNear);
    float f = float(zFar);
    return (2.0 * n) / (f + n - depth * (f - n));
}

float nonLinearize(float depth) {
    float n = float(zNear);
    float f = float(zFar);
    return -(2.0 * n - depth * (f + n)) / (depth * (f - n));
}

vec2 recombinePrecision(vec4 value) {
    return value.xy;
}

float chebyshevUpperBound(vec2 moments, float distanceToLight) {
    if (distanceToLight <= moments.x) {
        return 1.0;
    }

    float variance = moments.y - (moments.x * moments.x);
    float d = distanceToLight - moments.x;
    float p_max = variance / (variance + d * d);
    float p = float(distanceToLight <= moments.x);
    p_max = max(p, p_max);
    return p_max;
}

vec3 computeMomentDepthsFromMSM(vec4 moments, vec4 normalizedShadowCoord) {
    vec3 z, c, d;
    float bias = 0.00003;
    vec4 b = momentInverseRotationMatrix * (moments - momentTranslationVector);
    b = (1.0 - bias) * b + bias * vec4(0.5);

    z.x = linearize(normalizedShadowCoord.z);
    d = vec3(1.0, z.x, z.x * z.x);

    float L10 = b.x;
    float L20 = b.y;
    float D11 = b.y - L10 * L10;
    float L21 = (b.z - L20 * L10) / D11;
    float D22 = b.w - L20 * L20 - L21 * L21 * D11;

    float y0 = d.x;
    float y1 = d.y - L10 * y0;
    float y2 = d.z - L20 * y0 - L21 * y1;

    y1 /= D11;
    y2 /= D22;

    c.z = y2;
    c.y = y1 - L21 * c.z;
    c.x = y0 - L10 * c.y - L20 * c.z;

    float p = c.y / c.z;
    float q = c.x / c.z;
    float D = ((p * p) / 4.0) - q;
    float r = sqrt(D);
    z.y = -(p / 2.0) - r;
    z.z = -(p / 2.0) + r;

    return z;
}

vec3 computeWeightsFromMSM(vec4 moments, vec3 z) {
    vec3 w;
    float bias = 0.00003;
    vec4 b = momentInverseRotationMatrix * (moments - momentTranslationVector);
    b = (1.0 - bias) * b + bias * vec4(0.5);

    w.x = (z.y * z.z - b.x * (z.y + z.z) + b.y) / ((z.x - z.y) * (z.x - z.z));
    w.y = (z.x * z.z - b.x * (z.x + z.z) + b.y) / ((z.z - z.y) * (z.x - z.y));
    w.z = 1.0 - w.x - w.y;
    return w;
}

float computeShadowIntensityFromMSM(vec4 moments, vec3 z) {
    float bias = 0.00003;
    vec4 b = momentInverseRotationMatrix * (moments - momentTranslationVector);
    b = (1.0 - bias) * b + bias * vec4(0.5);

    if (z.x <= z.y) {
        return 1.0;
    } else if (z.x <= z.z) {
        return clamp((1.0 - clamp((z.x * z.z - b.x * (z.x + z.z) + b.y) / ((z.z - z.y) * (z.x - z.y)), 0.0, 1.0)),
                     shadowIntensity, 1.0);
    } else {
        return clamp(
            (1.0 - clamp(1.0 - (z.y * z.z - b.x * (z.y + z.z) + b.y) / ((z.x - z.y) * (z.x - z.z)), 0.0, 1.0)),
            shadowIntensity, 1.0);
    }
}

float computeBlockerSearchWidth() {
    if (shadowMapWidth <= 1024) {
        return float(lightSourceRadius) / float(shadowMapWidth);
    }
    return float(lightSourceRadius) / 1024.0;
}

float computeAverageBlockerDepthBasedOnPCF(vec4 normalizedShadowCoord) {
    float averageDepth = 0.0;
    int numberOfBlockers = 0;
    float blockerSearchWidth = computeBlockerSearchWidth();
    int halfFilter = (blockerSearchSize - 1) / 2;
    float uvStep = (halfFilter > 0) ? (blockerSearchWidth / float(halfFilter)) : 0.0;

    for (int h = -halfFilter; h <= halfFilter; h++) {
        for (int w = -halfFilter; w <= halfFilter; w++) {
            float distanceFromLight = texture(shadowMap, normalizedShadowCoord.xy + vec2(float(w), float(h)) * uvStep).z;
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

float computeAverageBlockerDepthBasedOnVSM(vec4 normalizedShadowCoord) {
    float blockerSearchWidth = computeBlockerSearchWidth();
    float stepSize = 2.0 * blockerSearchWidth / float(blockerSearchSize);
    int halfFilter = (blockerSearchSize - 1) / 2;
    float zunocc = linearize(normalizedShadowCoord.z);
    vec2 moments = vec2(0.0);

    if (SAT == 1) {
        float div = 2.0 * blockerSearchWidth / stepSize;
        float SATFilterSize = div / 2.0;

        float xmax = normalizedShadowCoord.x + div * stepSize;
        float xmin = normalizedShadowCoord.x - (div + 1.0) * stepSize;
        float ymax = normalizedShadowCoord.y + div * stepSize;
        float ymin = normalizedShadowCoord.y - (div + 1.0) * stepSize;

        vec4 A = texture(SATShadowMap, vec2(xmin, ymin));
        vec4 B = texture(SATShadowMap, vec2(xmax, ymin));
        vec4 C = texture(SATShadowMap, vec2(xmin, ymax));
        vec4 D = texture(SATShadowMap, vec2(xmax, ymax));
        moments = recombinePrecision((D + A - B - C) / float(SATFilterSize * SATFilterSize)).xy;
    } else {
        float uvStep = (halfFilter > 0) ? (blockerSearchWidth / float(halfFilter)) : 0.0;
        for (int h = -halfFilter; h <= halfFilter; h++) {
            for (int w = -halfFilter; w <= halfFilter; w++) {
                moments += recombinePrecision(
                               texture(SATShadowMap, normalizedShadowCoord.xy + vec2(float(w), float(h)) * uvStep))
                               .xy;
            }
        }
        moments.xy /= float(blockerSearchSize * blockerSearchSize);
    }

    moments.xy += 0.5;

    float averageDepth = moments.x;
    float probability = chebyshevUpperBound(moments, zunocc);
    if (probability > 0.99) {
        return 1.0;
    }
    return nonLinearize((averageDepth - probability * zunocc) / (1.0 - probability));
}

float computeAverageBlockerDepthBasedOnESM(vec4 normalizedShadowCoord) {
    float blockerSearchWidth = computeBlockerSearchWidth();
    float stepSize = 2.0 * blockerSearchWidth / float(blockerSearchSize);
    int halfFilter = (blockerSearchSize - 1) / 2;

    float averageDepth = 0.0;
    float averageExponential = 0.0;
    float zunocc = 0.0;
    float c = 80.0;
    vec3 sum = vec3(0.0);

    if (SAT == 1) {
        float div = 2.0 * blockerSearchWidth / stepSize;
        float SATFilterSize = div / 2.0;

        float xmax = normalizedShadowCoord.x + div * stepSize;
        float xmin = normalizedShadowCoord.x - (div + 1.0) * stepSize;
        float ymax = normalizedShadowCoord.y + div * stepSize;
        float ymin = normalizedShadowCoord.y - (div + 1.0) * stepSize;

        vec3 A = texture(SATShadowMap, vec2(xmin, ymin)).xyz;
        vec3 B = texture(SATShadowMap, vec2(xmax, ymin)).xyz;
        vec3 C = texture(SATShadowMap, vec2(xmin, ymax)).xyz;
        vec3 D = texture(SATShadowMap, vec2(xmax, ymax)).xyz;
        vec3 satSum = (D + A - B - C) / float(SATFilterSize * SATFilterSize);

        averageDepth = satSum.x;
        averageExponential = satSum.y;
        zunocc = satSum.z;
    } else {
        float uvStep = (halfFilter > 0) ? (blockerSearchWidth / float(halfFilter)) : 0.0;
        for (int h = -halfFilter; h <= halfFilter; h++) {
            for (int w = -halfFilter; w <= halfFilter; w++) {
                sum += texture(SATShadowMap, normalizedShadowCoord.xy + vec2(float(w), float(h)) * uvStep).xyz;
            }
        }
        float norm = float(blockerSearchSize * blockerSearchSize);
        averageDepth = sum.x / norm;
        averageExponential = sum.y / norm;
        zunocc = sum.z / norm;
    }

    float linZ = linearize(normalizedShadowCoord.z);
    float probability = exp(-c * linZ) * averageExponential;
    if (probability > 0.91) {
        return 1.0;
    }
    float zocc = (averageDepth - exp(-c * linZ) * zunocc) / (1.0 - probability);
    return nonLinearize(zocc);
}

float computeAverageBlockerDepthBasedOnMSM(vec4 normalizedShadowCoord) {
    float bias = 0.01;
    float averageDepth = 0.0;
    float blockerSearchWidth = float(lightSourceRadius) / float(shadowMapWidth);
    float stepSize = 2.0 * blockerSearchWidth / float(blockerSearchSize);
    int halfFilter = (blockerSearchSize - 1) / 2;
    vec4 moments = vec4(0.0);
    float sum = 0.0;

    if (SAT == 1) {
        float div = 2.0 * blockerSearchWidth / stepSize;
        float SATFilterSize = div / 2.0;

        float xmax = normalizedShadowCoord.x + div * stepSize;
        float xmin = normalizedShadowCoord.x - (div + 1.0) * stepSize;
        float ymax = normalizedShadowCoord.y + div * stepSize;
        float ymin = normalizedShadowCoord.y - (div + 1.0) * stepSize;

        vec4 A = texture(SATShadowMap, vec2(xmin, ymin));
        vec4 B = texture(SATShadowMap, vec2(xmax, ymin));
        vec4 C = texture(SATShadowMap, vec2(xmin, ymax));
        vec4 D = texture(SATShadowMap, vec2(xmax, ymax));
        moments = (D + A - B - C) / float(SATFilterSize * SATFilterSize);
    } else {
        float uvStep = (halfFilter > 0) ? (blockerSearchWidth / float(halfFilter)) : 0.0;
        for (int h = -halfFilter; h <= halfFilter; h++) {
            for (int w = -halfFilter; w <= halfFilter; w++) {
                moments += texture(SATShadowMap, normalizedShadowCoord.xy + vec2(float(w), float(h)) * uvStep);
            }
        }
        moments /= float(blockerSearchSize * blockerSearchSize);
    }

    vec3 depths = computeMomentDepthsFromMSM(moments, normalizedShadowCoord);
    vec3 weights = 1.0 - computeWeightsFromMSM(moments, depths);

    if (depths.x > depths.y) {
        averageDepth += weights.y * depths.y;
        sum += weights.y;
    }

    if (depths.x > depths.z) {
        averageDepth += weights.z * depths.z;
        sum += weights.z;
    }

    averageDepth += bias * depths.x;
    sum += bias;

    if (sum > 1.0 - bias) {
        return 1.0;
    } else {
        return nonLinearize(averageDepth / sum);
    }
}

float computePenumbraWidth(float averageDepth, float distanceToLight) {
    if (averageDepth < 0.99) {
        return 0.0;
    }

    float penumbraWidth = ((distanceToLight - averageDepth) / averageDepth) * float(lightSourceRadius);
    return (float(zNear) * penumbraWidth) / distanceToLight;
}

float PCF(float penumbraWidth, vec4 normalizedShadowCoord) {
    float illuminationCount = 0.0;
    float stepSize = 2.0 * penumbraWidth / float(kernelSize);
    int halfFilter = (kernelSize - 1) / 2;

    if (stepSize <= 0.0 || stepSize >= 1.0) {
        return 1.0;
    }

    float uvStep = (halfFilter > 0) ? (penumbraWidth / float(halfFilter)) : 0.0;
    for (int h = -halfFilter; h <= halfFilter; h++) {
        for (int w = -halfFilter; w <= halfFilter; w++) {
            float distanceFromLight = texture(shadowMap, normalizedShadowCoord.xy + vec2(float(w), float(h)) * uvStep).z;
            if (normalizedShadowCoord.z <= distanceFromLight) {
                illuminationCount += 1.0;
            } else {
                illuminationCount += shadowIntensity;
            }
        }
    }

    return illuminationCount / float(kernelSize * kernelSize);
}

float VSM(float penumbraWidth, vec4 normalizedShadowCoord) {
    float stepSize = 2.0 * penumbraWidth / float(kernelSize);
    int halfFilter = (kernelSize - 1) / 2;

    if (stepSize <= 0.0 || stepSize >= 1.0) {
        return 1.0;
    }

    vec2 moments = vec2(0.0);

    if (SAT == 1) {
        float div = 2.0 * penumbraWidth / stepSize;
        float SATFilterSize = div / 2.0;

        float xmax = normalizedShadowCoord.x + div * stepSize;
        float xmin = normalizedShadowCoord.x - (div + 1.0) * stepSize;
        float ymax = normalizedShadowCoord.y + div * stepSize;
        float ymin = normalizedShadowCoord.y - (div + 1.0) * stepSize;

        vec4 A = texture(SATShadowMap, vec2(xmin, ymin));
        vec4 B = texture(SATShadowMap, vec2(xmax, ymin));
        vec4 C = texture(SATShadowMap, vec2(xmin, ymax));
        vec4 D = texture(SATShadowMap, vec2(xmax, ymax));
        moments = recombinePrecision((D + A - B - C) / float(SATFilterSize * SATFilterSize)).xy;
    } else {
        float uvStep = (halfFilter > 0) ? (penumbraWidth / float(halfFilter)) : 0.0;
        for (int h = -halfFilter; h <= halfFilter; h++) {
            for (int w = -halfFilter; w <= halfFilter; w++) {
                moments += recombinePrecision(
                               texture(SATShadowMap, normalizedShadowCoord.xy + vec2(float(w), float(h)) * uvStep))
                               .xy;
            }
        }
        moments /= float(kernelSize * kernelSize);
    }

    moments.xy += 0.5;
    return clamp(mix(chebyshevUpperBound(moments, linearize(normalizedShadowCoord.z)), 1.0, shadowIntensity), 0.0, 1.0);
}

float ESM(float penumbraWidth, vec4 normalizedShadowCoord) {
    float stepSize = 2.0 * penumbraWidth / float(kernelSize);
    int halfFilter = (kernelSize - 1) / 2;

    if (stepSize <= 0.0 || stepSize >= 1.0) {
        return 1.0;
    }

    float c = 80.0;
    float averageExponential = 0.0;

    if (SAT == 1) {
        float div = 2.0 * penumbraWidth / stepSize;
        float SATFilterSize = div / 2.0;

        float xmax = normalizedShadowCoord.x + div * stepSize;
        float xmin = normalizedShadowCoord.x - (div + 1.0) * stepSize;
        float ymax = normalizedShadowCoord.y + div * stepSize;
        float ymin = normalizedShadowCoord.y - (div + 1.0) * stepSize;

        float A = texture(SATShadowMap, vec2(xmin, ymin)).y;
        float B = texture(SATShadowMap, vec2(xmax, ymin)).y;
        float C = texture(SATShadowMap, vec2(xmin, ymax)).y;
        float D = texture(SATShadowMap, vec2(xmax, ymax)).y;
        averageExponential = (D + A - B - C) / float(SATFilterSize * SATFilterSize);
    } else {
        float uvStep = (halfFilter > 0) ? (penumbraWidth / float(halfFilter)) : 0.0;
        for (int h = -halfFilter; h <= halfFilter; h++) {
            for (int w = -halfFilter; w <= halfFilter; w++) {
                averageExponential +=
                    texture(SATShadowMap, normalizedShadowCoord.xy + vec2(float(w), float(h)) * uvStep).y;
            }
        }
        averageExponential /= float(kernelSize * kernelSize);
    }

    float distanceFromLight = texture(SATShadowMap, normalizedShadowCoord.xy).x + 0.0001;
    float linZ = linearize(normalizedShadowCoord.z);
    float visibility = clamp(exp(-c * linZ) * averageExponential, shadowIntensity, 1.0);

    if (distanceFromLight > linZ && visibility == shadowIntensity) {
        return 1.0;
    }
    return visibility;
}

float MSM(float penumbraWidth, vec4 normalizedShadowCoord) {
    float stepSize = 2.0 * penumbraWidth / float(kernelSize);
    int halfFilter = (kernelSize - 1) / 2;

    if (stepSize <= 0.0 || stepSize >= 1.0) {
        return 1.0;
    }

    vec4 moments = vec4(0.0);

    if (SAT == 1) {
        float div = 2.0 * penumbraWidth / stepSize;
        float SATFilterSize = div / 2.0;

        float xmax = normalizedShadowCoord.x + div * stepSize;
        float xmin = normalizedShadowCoord.x - (div + 1.0) * stepSize;
        float ymax = normalizedShadowCoord.y + div * stepSize;
        float ymin = normalizedShadowCoord.y - (div + 1.0) * stepSize;

        vec4 A = texture(SATShadowMap, vec2(xmin, ymin));
        vec4 B = texture(SATShadowMap, vec2(xmax, ymin));
        vec4 C = texture(SATShadowMap, vec2(xmin, ymax));
        vec4 D = texture(SATShadowMap, vec2(xmax, ymax));
        moments = (D + A - B - C) / float(SATFilterSize * SATFilterSize);
    } else {
        float uvStep = (halfFilter > 0) ? (penumbraWidth / float(halfFilter)) : 0.0;
        for (int h = -halfFilter; h <= halfFilter; h++) {
            for (int w = -halfFilter; w <= halfFilter; w++) {
                moments += texture(SATShadowMap, normalizedShadowCoord.xy + vec2(float(w), float(h)) * uvStep);
            }
        }
        moments /= float(kernelSize * kernelSize);
    }

    vec3 depths = computeMomentDepthsFromMSM(moments, normalizedShadowCoord);
    return computeShadowIntensityFromMSM(moments, depths);
}

float computeVisibilityFromHSM(vec4 normalizedShadowCoord) {
    float mipLevel = float(shadowMapWidth) / 1024.0 + 0.5;
    if (shadowMapWidth > 1024) {
        mipLevel = 1.75;
    }
    vec2 minMax = textureLod(hierarchicalShadowMap, normalizedShadowCoord.xy, mipLevel).xy;

    if (normalizedShadowCoord.z <= minMax.x) {
        return 1.0;
    } else if (normalizedShadowCoord.z > minMax.y) {
        return shadowIntensity;
    }
    return 0.555;
}

float percentageCloserSoftShadows(vec4 normalizedShadowCoord) {
    float averageDepth = computeAverageBlockerDepthBasedOnPCF(normalizedShadowCoord);
    float penumbraWidth = computePenumbraWidth(averageDepth, normalizedShadowCoord.z);
    return PCF(penumbraWidth, normalizedShadowCoord);
}

float summedAreaVarianceShadowMapping(vec4 normalizedShadowCoord) {
    float averageDepth = computeAverageBlockerDepthBasedOnPCF(normalizedShadowCoord);
    float penumbraWidth = computePenumbraWidth(averageDepth, normalizedShadowCoord.z);
    return VSM(penumbraWidth, normalizedShadowCoord);
}

float varianceSoftShadowMapping(vec4 normalizedShadowCoord) {
    float visibility = computeVisibilityFromHSM(normalizedShadowCoord);
    if (visibility == shadowIntensity || visibility == 1.0) {
        return visibility;
    }

    float averageDepth = computeAverageBlockerDepthBasedOnVSM(normalizedShadowCoord);
    float penumbraWidth = computePenumbraWidth(averageDepth, normalizedShadowCoord.z);
    return VSM(penumbraWidth, normalizedShadowCoord);
}

float exponentialSoftShadowMapping(vec4 normalizedShadowCoord) {
    float averageDepth = computeAverageBlockerDepthBasedOnESM(normalizedShadowCoord);
    float penumbraWidth = computePenumbraWidth(averageDepth, normalizedShadowCoord.z);
    return ESM(penumbraWidth, normalizedShadowCoord);
}

float momentSoftShadowMapping(vec4 normalizedShadowCoord) {
    float averageDepth = computeAverageBlockerDepthBasedOnMSM(normalizedShadowCoord);
    float penumbraWidth = computePenumbraWidth(averageDepth, normalizedShadowCoord.z);
    return MSM(penumbraWidth, normalizedShadowCoord);
}

void main() {
    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.x == 0.0) {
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
