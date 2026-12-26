#version 450 core

struct L0Leaf {
    vec4 min0;
    vec4 max0;
    vec4 min1;
    vec4 max1;
    uvec4 masks;
    uvec2 litMask;
    uvec2 pad;
};

layout(std430, binding = 0) readonly buffer L0Leaves {
    L0Leaf l0Leaves[];
};

layout(std430, binding = 1) readonly buffer FullShadowFlags {
    uint fullShadowFlags[];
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
uniform uvec2 l0Dims;
uniform uvec2 l1Dims;
uniform uvec2 l2Dims;
uniform uint l3FsOffset;
uniform uint l2FsOffset;
uniform uint l1FsOffset;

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

    uint tx = uint(px.x) >> 3u;
    uint ty = uint(px.y) >> 3u;
    uint tileIdx = ty * l0Dims.x + tx;
    uint l1x = tx >> 2u;
    uint l1y = ty >> 2u;
    uint l1Idx = l1y * l1Dims.x + l1x;
    uint l2x = l1x >> 2u;
    uint l2y = l1y >> 2u;
    uint l2Idx = l2y * l2Dims.x + l2x;
    uint l3Idx = (l2y >> 2u) * ((l2Dims.x + 3u) >> 2u) + (l2x >> 2u);

    L0Leaf leaf = l0Leaves[tileIdx];
    uvec2 activeMask = leaf.masks.xy | leaf.masks.zw;
    uint lx = uint(px.x) & 7u;
    uint ly = uint(px.y) & 7u;
    uint localIdx = ly * 8u + lx;
    uint bit = 1u << (localIdx & 31u);
    bool isActive = (((localIdx < 32u) ? activeMask.x : activeMask.y) & bit) != 0u;
    bool lit = (((localIdx < 32u) ? leaf.litMask.x : leaf.litMask.y) & bit) != 0u;
    if (isActive && (fullShadowFlags[l3FsOffset + l3Idx] != 0u || fullShadowFlags[l2FsOffset + l2Idx] != 0u ||
                     fullShadowFlags[l1FsOffset + l1Idx] != 0u)) {
        lit = false;
    }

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
