#version 450 core

uniform sampler2DShadow shadowMapCompare;
uniform sampler2D texture0;
uniform sampler2D texture1;
uniform sampler2D texture2;
uniform int useTextureForColoring;
uniform int useMeshColor;
uniform vec3 lightPosition;
uniform float shadowIntensity;
uniform int shadowMapWidth;
uniform int shadowMapHeight;
uniform int tricubicPCF;
uniform int kernelOrder;
uniform int penumbraSize;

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

vec4 cubic(float v) {
    vec4 n = vec4(1.0, 2.0, 3.0, 4.0) - v;
    vec4 s = n * n * n;
    float x = s.x;
    float y = s.y - 4.0 * s.x;
    float z = s.z - 4.0 * s.y + 6.0 * s.x;
    float w = 6.0 - x - y - z;
    return vec4(x, y, z, w) * (1.0 / 6.0);
}

float textureBicubicPCF(sampler2DShadow samplerTex, vec3 shadowCoord, vec2 texSize, vec2 invTexSize) {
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

float evalPCF(vec3 normalizedShadowCoord) {
    vec2 invTexSize = vec2(1.0 / float(shadowMapWidth), 1.0 / float(shadowMapHeight));
    vec2 texSize = vec2(float(shadowMapWidth), float(shadowMapHeight));
    int halfR = max(kernelOrder / 2, 1);
    float stepTexels = float(max(penumbraSize, 1)) / float(halfR);
    vec2 stepUV = stepTexels * invTexSize;
    float visSum = 0.0;
    int count = 0;

    if (tricubicPCF == 1) {
        for (int h = -halfR; h <= halfR; h++) {
            for (int w = -halfR; w <= halfR; w++) {
                vec2 uv = normalizedShadowCoord.st + vec2(float(w), float(h)) * stepUV;
                visSum += textureBicubicPCF(shadowMapCompare, vec3(uv, normalizedShadowCoord.z), texSize, invTexSize);
                count++;
            }
        }
    } else {
        for (int h = -halfR; h <= halfR; h++) {
            for (int w = -halfR; w <= halfR; w++) {
                vec2 uv = normalizedShadowCoord.st + vec2(float(w), float(h)) * stepUV;
                visSum += texture(shadowMapCompare, vec3(uv, normalizedShadowCoord.z));
                count++;
            }
        }
    }

    return mix(shadowIntensity, 1.0, visSum / float(max(count, 1)));
}

void main() {
    vec3 N = normalize(vNormalEye);
    vec3 L = normalize(lightPosition - vPosEye);
    vec3 shadowN = gl_FrontFacing ? N : -N;
    float shadow = (dot(shadowN, L) <= 0.0) ? shadowIntensity : 1.0;

    if (shadow == 1.0 && vShadowCoord.w > 0.0) {
        vec3 sc = vShadowCoord.xyz / vShadowCoord.w;
        shadow = evalPCF(sc);
    }

    fragColor = shadePhong(vPosEye, N, L, shadow);
}
