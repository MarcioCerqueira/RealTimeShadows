#version 450 core

uniform sampler2D shadowMap;
uniform sampler2D texture0;
uniform sampler2D texture1;
uniform sampler2D texture2;
uniform int useTextureForColoring;
uniform int useMeshColor;
uniform vec3 lightPosition;
uniform float shadowIntensity;
uniform mat4 mQuantizationInverse;
uniform vec4 tQuantization;
uniform float zNear;
uniform float zFar;
uniform float lightDepthMin;
uniform float lightDepthMax;
uniform int VSM;
uniform int ESM;
uniform int EVSM;
uniform int MSM;

in vec3 vPosEye;
in vec3 vNormalEye;
in vec4 vShadowCoord;
in vec3 vTexCoord;
in vec3 vMeshColor;

layout(location = 0) out vec4 fragColor;

vec4 computeAlbedo() {
    if (useTextureForColoring == 1) {
        if (vTexCoord.b > 0.99 && vTexCoord.b < 1.001) {
            return texture(texture0, vTexCoord.rg);
        } else if (vTexCoord.b > 1.999 && vTexCoord.b < 2.001) {
            return texture(texture1, vTexCoord.rg);
        } else if (vTexCoord.b > 2.999 && vTexCoord.b < 3.001) {
            return texture(texture2, vTexCoord.rg);
        }
        return vec4(vMeshColor, 1.0);
    } else if (useMeshColor == 1) {
        return vec4(vMeshColor, 1.0);
    }
    return vec4(0.04, 0.04, 0.04, 1.0);
}

vec4 shadePhong(vec3 posEye, vec3 normalEye, vec3 L, float shadow) {
    const vec4 lightAmbient = vec4(0.4, 0.4, 0.4, 1.0);
    const vec4 lightDiffuse = vec4(0.5, 0.5, 0.5, 1.0);
    const vec4 lightSpecular = vec4(0.25, 0.25, 0.25, 1.0);
    float specShadow = shadow - shadowIntensity;

    vec3 E = normalize(-posEye);
    vec3 R = normalize(-reflect(L, normalEye));

    vec4 Idiff = lightDiffuse * max(dot(normalEye, L), 0.0);
    vec4 Ispec = specShadow * lightSpecular * pow(max(dot(R, E), 0.0), 3.0);
    return shadow * computeAlbedo() * (Idiff + Ispec + lightAmbient);
}

float linearizeLightTight(float depth) {
    float zNdc = 2.0 * depth - 1.0;
    float eyeZ = (2.0 * zNear * zFar) / (zFar + zNear - zNdc * (zFar - zNear));
    return clamp((eyeZ - lightDepthMin) / max(lightDepthMax - lightDepthMin, 1e-4), 0.0, 1.0);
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

void main() {
    vec3 N = normalize(vNormalEye);
    vec3 L = normalize(lightPosition - vPosEye);
    vec3 shadowN = gl_FrontFacing ? N : -N;
    float shadow = (dot(shadowN, L) <= 0.0) ? shadowIntensity : 1.0;

    if (shadow == 1.0 && vShadowCoord.w > 0.0) {
        vec3 sc = vShadowCoord.xyz / vShadowCoord.w;
        if (VSM == 1) {
            shadow = varianceShadowMapping(sc);
        } else if (ESM == 1) {
            shadow = exponentialShadowMapping(sc);
        } else if (EVSM == 1) {
            shadow = exponentialVarianceShadowMapping(sc);
        } else if (MSM == 1) {
            shadow = hamburger4MSM(sc);
        }
    }

    fragColor = shadePhong(vPosEye, N, L, shadow);
}
