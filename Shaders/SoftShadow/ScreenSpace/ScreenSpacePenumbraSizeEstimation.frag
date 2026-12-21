#version 450 core

uniform sampler2D vertexMap;
uniform sampler2D normalMap;
uniform sampler2D hardShadowMap;
uniform sampler2D hierarchicalShadowMap;
uniform mat4 MVP;
uniform float shadowIntensity;
uniform int kernelSize;

in vec2 f_texcoord;

layout(location = 0) out vec4 fragOut0;
layout(location = 1) out vec4 fragOut1;

void main() {
    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.x == 0.0) {
        discard;
    }

    vec4 shadow = texture(hardShadowMap, f_texcoord.xy);
    float visibility = 0.0;

    if (shadow.b == 1.0) {
        float centralShadow = (shadow.r == shadowIntensity) ? 0.0 : 1.0;
        float illuminationCount = centralShadow;

        float neighbourShadow = texture(hardShadowMap, f_texcoord.xy + vec2(shadow.a, shadow.a)).r;
        illuminationCount += (neighbourShadow == shadowIntensity) ? 0.0 : 1.0;

        neighbourShadow = texture(hardShadowMap, f_texcoord.xy + vec2(-shadow.a, -shadow.a)).r;
        illuminationCount += (neighbourShadow == shadowIntensity) ? 0.0 : 1.0;

        neighbourShadow = texture(hardShadowMap, f_texcoord.xy + vec2(shadow.a, -shadow.a)).r;
        illuminationCount += (neighbourShadow == shadowIntensity) ? 0.0 : 1.0;

        neighbourShadow = texture(hardShadowMap, f_texcoord.xy + vec2(-shadow.a, shadow.a)).r;
        illuminationCount += (neighbourShadow == shadowIntensity) ? 0.0 : 1.0;

        visibility = illuminationCount / 5.0;
    }

    vec4 position = MVP * vertex;

    fragOut0 = vec4(shadow.r, shadow.gb, visibility);
    fragOut1 = position;
}
