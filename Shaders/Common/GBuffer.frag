#version 450 core

uniform sampler2D texture0;
uniform sampler2D texture1;
uniform sampler2D texture2;
uniform int useTextureForColoring;
uniform int useMeshColor;

in vec4 GBufferNormal;
in vec4 GBufferVertex;
in vec3 GBufferColor;
in vec3 GBufferTextureCoordinates;

layout(location = 0) out vec4 fragOut0;
layout(location = 1) out vec4 fragOut1;
layout(location = 2) out vec4 fragOut2;

vec4 computeFragmentColor() {
    vec4 sceneColor;
    if (useTextureForColoring == 1) {
        if (GBufferTextureCoordinates.b > 0.99 && GBufferTextureCoordinates.b < 1.001) {
            sceneColor = texture(texture0, GBufferTextureCoordinates.rg);
        } else if (GBufferTextureCoordinates.b > 1.999 && GBufferTextureCoordinates.b < 2.001) {
            sceneColor = texture(texture1, GBufferTextureCoordinates.rg);
        } else if (GBufferTextureCoordinates.b > 2.999 && GBufferTextureCoordinates.b < 3.001) {
            sceneColor = texture(texture2, GBufferTextureCoordinates.rg);
        } else {
            sceneColor = vec4(GBufferColor, 1.0);
        }
    } else if (useMeshColor == 1) {
        sceneColor = vec4(GBufferColor, 1.0);
    } else {
        sceneColor = vec4(0.04, 0.04, 0.04, 1.0);
    }
    return sceneColor;
}

void main() {
    fragOut0 = GBufferVertex;
    fragOut1 = vec4(GBufferNormal.xyz, float(gl_FrontFacing));
    fragOut2 = computeFragmentColor();
}
