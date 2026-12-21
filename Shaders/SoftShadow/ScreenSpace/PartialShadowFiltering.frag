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
uniform float sigmaColor;
uniform float sigmaSpace;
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

float computeVisibilityFromHSM(vec4 normalizedShadowCoord) {
    return 0.555;
}

float computeAverageBlockerDepthBasedOnSSPCSS() {
    float averageDepth = 0.0;
    float numberOfBlockers = 0.0;
    vec2 blockerSearch = vec2(float(lightSourceRadius)) / vec2(float(windowWidth), float(windowHeight));
    vec2 stepSize = 2.0 * blockerSearch / float(blockerSearchSize);

    float value = texture(hardShadowMap, f_texcoord.xy).g;
    float invSigmaColor = 0.5 / (sigmaColor * sigmaColor);
    float invSigmaSpace = 0.5 / (sigmaSpace * sigmaSpace);

    for (float h = -blockerSearch.y; h <= blockerSearch.y; h += stepSize.y) {
        vec2 shadow = texture(hardShadowMap, f_texcoord.xy + vec2(0.0, h)).rg;

        if (shadow.r == shadowIntensity) {
            float space = h * h;
            float color = (value - shadow.g) * (value - shadow.g);
            float weight = exp(-(space * invSigmaSpace + color * invSigmaColor));
            averageDepth += weight * shadow.g;
            numberOfBlockers += weight;
        }
    }

    if (numberOfBlockers == 0.0) {
        return value;
    } else {
        return averageDepth / numberOfBlockers;
    }
}

float computeAverageBlockerDepthBasedOnSSABSS(vec4 normalizedShadowCoord) {
    float averageDepth = 0.0;
    float numberOfBlockers = 0.0;
    float filterWidth = (float(blockerSearchSize) - 1.0) * 0.5;
    vec2 blockerSearch = vec2(float(lightSourceRadius)) / vec2(float(shadowMapWidth), float(shadowMapHeight));
    vec2 uvStep = blockerSearch / filterWidth;

    for (float w = -filterWidth; w <= filterWidth; w += 1.0) {
        for (float h = -filterWidth; h <= filterWidth; h += 1.0) {
            float distanceFromLight = texture(shadowMap, normalizedShadowCoord.xy + vec2(w, h) * uvStep).z;
            if (normalizedShadowCoord.z > distanceFromLight) {
                averageDepth += distanceFromLight;
                numberOfBlockers += 1.0;
            }
        }
    }

    if (numberOfBlockers == 0.0) {
        return 1.0;
    } else {
        return averageDepth / numberOfBlockers;
    }
}

float computeAverageBlockerDepthBasedOnSSSM(vec4 normalizedShadowCoord) {
    vec2 blockerSearch = vec2(float(lightSourceRadius)) / vec2(float(shadowMapWidth), float(shadowMapHeight));
    vec2 stepSize = 2.0 * blockerSearch / float(blockerSearchSize);
    vec2 value = texture(hardShadowMap, f_texcoord.xy).gb;
    vec4 temp = normalizedShadowCoord;
    float distanceVal = texture(shadowMap, normalizedShadowCoord.xy).z;

    for (float h = -blockerSearch.y; h <= blockerSearch.y; h += stepSize.y) {
        float currentDistance = texture(shadowMap, normalizedShadowCoord.xy + vec2(0.0, h)).z;
        if (abs(distanceVal - currentDistance) < blockerThreshold) {
            temp.y = normalizedShadowCoord.y + h;
            vec4 world = inverseLightMVP * temp;
            vec4 camera = MVP * world;
            vec2 averageDepth = texture(hardShadowMap, ((camera.xy / camera.w) + 1.0) * 0.5).gb;
            value += averageDepth;
        } else {
            for (float w = -blockerSearch.x; w <= blockerSearch.x; w += stepSize.x) {
                float distanceFromLight = texture(shadowMap, normalizedShadowCoord.xy + vec2(w, h)).z;
                if (normalizedShadowCoord.z > distanceFromLight) {
                    value.r += distanceFromLight;
                    value.g += 1.0;
                }
            }
        }
    }

    if (value.g == 0.0) {
        return 1.0;
    } else {
        return value.r / value.g;
    }
}

float computePenumbraWidth(float averageDepth, float distanceToLight, vec4 vertex) {
    if (averageDepth < 0.99) {
        return 0.0;
    }

    float deye = -(MV * vertex).z / 150.0;
    float dscreen = 1.0 / (2.0 * tan(fov / 2.0));
    float penumbraWidth = ((distanceToLight - averageDepth) / averageDepth) * float(lightSourceRadius);
    return dscreen * penumbraWidth / deye;
}

float bilateralShadowFiltering(float penumbraWidth) {
    float illuminationCount = 0.0;
    float count = 0.0;
    float stepSize = 2.0 * penumbraWidth / float(kernelSize);

    if (stepSize <= 0.0 || stepSize >= 1.0) {
        return 1.0;
    }

    float invSigmaColor = 0.5 / (sigmaColor * sigmaColor);
    float invSigmaSpace = 0.5 / (sigmaSpace * sigmaSpace);
    float sigma = 1.0;
    float value = texture(hardShadowMap, f_texcoord.xy).r;

    for (float w = -penumbraWidth; w <= penumbraWidth; w += stepSize) {
        float shadow = texture(hardShadowMap, f_texcoord.xy + vec2(w, 0.0)).r;

        if (shadow > 0.0) {
            float space = w * w;
            float color = (value - shadow) * (value - shadow);
            if (SSABSS == 1 || SSRBSSM == 1) {
                sigma = normalize(normalMatrix * texture(normalMap, f_texcoord.xy).xyz).z * 1000.0;
            }
            float weight = exp(-(space * invSigmaSpace + color * invSigmaColor) / sigma);
            illuminationCount += weight * shadow;
            count += weight;
        }
    }

    return illuminationCount / max(count, 1e-6);
}

float linearize(float depth) {
    float n = 1.0;
    float f = 1000.0;
    return (2.0 * n) / (f + n - depth * (f - n));
}

float adjustColor(float centralColor, float currentColor, float centralDepth, float currentDepth) {
    if (currentColor == 0.0) {
        return centralColor;
    } else if (abs(linearize(currentDepth) - linearize(centralDepth)) >= 0.0025) {
        return centralColor;
    } else if (currentColor <= shadowIntensity && centralColor == 1.0) {
        return centralColor;
    } else if (currentColor == 1.0 && centralColor <= shadowIntensity) {
        return centralColor;
    } else {
        return currentColor;
    }
}

vec2 meanShadowFiltering(float penumbraWidth) {
    float illuminationCount = 0.0;
    float count = 0.0;
    float stepSize = 2.0 * penumbraWidth / float(kernelSize);

    if (stepSize <= 0.0 || stepSize >= 1.0) {
        return vec2(1.0);
    }

    vec4 color = texture(hardShadowMap, f_texcoord.xy);

    for (float w = -penumbraWidth; w <= penumbraWidth; w += stepSize) {
        vec4 currentColor = texture(hardShadowMap, f_texcoord.xy + vec2(w, 0.0));
        currentColor.r = adjustColor(color.r, currentColor.r, color.g, currentColor.g);
        illuminationCount += currentColor.r;
        count += 1.0;
    }

    return vec2(illuminationCount / max(count, 1.0), color.g);
}

vec2 gaussianShadowFiltering(float penumbraWidth) {
    float illuminationCount = 0.0;
    float count = 0.0;
    float stepSize = 2.0 * penumbraWidth / float(kernelSize);
    float invSigmaSpace = 0.5 / (sigmaSpace * sigmaSpace);

    if (stepSize <= 0.0 || stepSize >= 1.0) {
        return vec2(1.0, 1.0);
    }

    for (float w = -penumbraWidth; w <= penumbraWidth; w += stepSize) {
        float shadow = texture(hardShadowMap, f_texcoord.xy + vec2(w, 0.0)).r;
        if (shadow > 0.0) {
            float weight = exp(-(w * w * invSigmaSpace));
            illuminationCount += weight * shadow;
            count += weight;
        }
    }

    return vec2(illuminationCount, count);
}

void main() {
    vec3 shadow = texture(hardShadowMap, f_texcoord.xy).rgb;

    if (shadow.r > 0.0) {
        vec4 vertex = texture(vertexMap, f_texcoord);
        vec4 shadowCoord = lightMVP * vertex;
        vec4 normalizedShadowCoord = shadowCoord / shadowCoord.w;

        float averageDepth = 0.0;
        if (SSPCSS == 1) {
            averageDepth = computeAverageBlockerDepthBasedOnSSPCSS();
        } else if (SSABSS == 1) {
            averageDepth = computeAverageBlockerDepthBasedOnSSABSS(normalizedShadowCoord);
        } else if (SSSM == 1) {
            averageDepth = computeAverageBlockerDepthBasedOnSSSM(normalizedShadowCoord);
        }

        float penumbraWidth = computePenumbraWidth(averageDepth, normalizedShadowCoord.z, vertex);
        if (SSPCSS == 1 || SSABSS == 1) {
            shadow.r = bilateralShadowFiltering(penumbraWidth);
            fragColor = vec4(shadow.r, penumbraWidth, 0.0, 1.0);
        } else if (SSSM == 1) {
            vec2 shadowFiltering = gaussianShadowFiltering(penumbraWidth);
            fragColor = vec4(shadow.r, penumbraWidth, shadowFiltering);
        } else if (SSRBSSM == 1) {
            float visibility = computeVisibilityFromHSM(normalizedShadowCoord);
            if (visibility == 1.0) {
                fragColor = vec4(shadow.r, 0.0, 0.0, 1.0);
            } else if (visibility == shadowIntensity) {
                fragColor = vec4(0.0, 0.0, 0.0, 1.0);
            } else {
                averageDepth = computeAverageBlockerDepthBasedOnSSABSS(normalizedShadowCoord);
                penumbraWidth = computePenumbraWidth(averageDepth, normalizedShadowCoord.z, vertex);
                shadow.r = bilateralShadowFiltering(penumbraWidth);
                fragColor = vec4(shadow.r, penumbraWidth, 0.0, 1.0);
            }
        } else {
            fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        }
    } else {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    }
}
