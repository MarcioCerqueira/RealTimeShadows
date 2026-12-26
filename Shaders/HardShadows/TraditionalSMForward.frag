#version 450 core

uniform sampler2DShadow shadowMapCompare;
uniform sampler2D texture0;
uniform sampler2D texture1;
uniform sampler2D texture2;
uniform int useTextureForColoring;
uniform int useMeshColor;
uniform vec3 lightPosition;
uniform float shadowIntensity;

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

void main() {
    vec3 N = normalize(vNormalEye);
    vec3 L = normalize(lightPosition - vPosEye);
    vec3 shadowN = gl_FrontFacing ? N : -N;
    float shadow = (dot(shadowN, L) <= 0.0) ? shadowIntensity : 1.0;

    if (shadow == 1.0 && vShadowCoord.w > 0.0) {
        vec3 sc = vShadowCoord.xyz / vShadowCoord.w;
        float vis = texture(shadowMapCompare, sc);
        shadow = mix(shadowIntensity, 1.0, vis);
    }

    fragColor = shadePhong(vPosEye, N, L, shadow);
}
