#version 450 core

uniform sampler2D shadowMap;
uniform sampler2D softShadowMap;
uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform mat4 MV;
uniform mat4 MVP;
uniform mat4 lightMVP;
uniform mat3 normalMatrix;
uniform vec3 lightPosition;
uniform float shadowIntensity;
uniform float zNear;
uniform float zFar;
uniform int windowWidth;
uniform int windowHeight;
uniform int shadowMapWidth;
uniform int shadowMapHeight;

in vec2 f_texcoord;

layout(location = 0) out vec4 fragColor;

float linearizeEyeDepth(float depth) {
    float zNdc = 2.0 * depth - 1.0;
    return (2.0 * zNear * zFar) / (zFar + zNear - zNdc * (zFar - zNear));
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
    vec2 shadow = vec2(0.0);
    shadow.r = computePreEvaluationBasedOnNormalOrientation(vertex, normal);

    if (shadowCoord.w > 0.0 && shadow.r == 1.0) {
        float distanceFromLight = texture(shadowMap, normalizedShadowCoord.st).z;
        shadow.r = (normalizedShadowCoord.z <= distanceFromLight) ? 1.0 : shadowIntensity;
        if (shadow.r == shadowIntensity) {
            shadow.g = linearizeEyeDepth(distanceFromLight);
        }
    }

    if (computePreEvaluationBasedOnNormalOrientation(vertex, normal) == shadowIntensity) {
        shadow.r = 0.0;
    }

    fragColor = vec4(shadow, 0.0, 1.0);
}
