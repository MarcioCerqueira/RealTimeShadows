#version 450 core

layout(std430, binding = 1) readonly buffer VisibilityBits {
    uint visibilityBits[];
};

uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform sampler2D colorMap;
uniform mat4 MV;
uniform mat3 normalMatrix;
uniform vec3 lightPosition;
uniform float shadowIntensity;
uniform int windowWidth;
uniform int windowHeight;

layout(location = 0) out vec4 fragColor;

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    if (px.x >= windowWidth || px.y >= windowHeight) {
        discard;
    }

    vec4 vertex = texelFetch(vertexMap, px, 0);
    if (vertex.w == 0.0) {
        discard;
    }

    uint pixelIdx = uint(px.y) * uint(windowWidth) + uint(px.x);
    bool lit = ((visibilityBits[pixelIdx >> 5u] >> (pixelIdx & 31u)) & 1u) != 0u;
    float shadow = lit ? 1.0 : shadowIntensity;

    vec4 normal = texelFetch(normalMap, px, 0);
    vec4 fragmentColor = texelFetch(colorMap, px, 0);

    vec3 posEye = (MV * vertex).xyz;
    vec3 rawN = normalMatrix * normal.xyz;
    float rawNLenSq = dot(rawN, rawN);
    bool validN = !any(isnan(rawN)) && !any(isinf(rawN)) && rawNLenSq > 1e-12;
    vec3 N = validN ? (rawN * inversesqrt(rawNLenSq)) : vec3(0.0);
    vec3 L = normalize(lightPosition - posEye);
    vec3 E = normalize(-posEye);
    vec3 R = normalize(-reflect(L, N));

    const vec4 lightAmbient = vec4(0.4, 0.4, 0.4, 1.0);
    const vec4 lightDiffuse = vec4(0.5, 0.5, 0.5, 1.0);
    const vec4 lightSpecular = vec4(0.25, 0.25, 0.25, 1.0);
    float specShadow = shadow - shadowIntensity;

    vec4 Idiff = lightDiffuse * max(dot(N, L), 0.0);
    vec4 Ispec = specShadow * lightSpecular * pow(max(dot(R, E), 0.0), 3.0);

    fragColor = shadow * fragmentColor * (Idiff + Ispec + lightAmbient);
}
