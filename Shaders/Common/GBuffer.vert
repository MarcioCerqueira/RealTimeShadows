#version 450 core

uniform mat4 MVP;
uniform mat3 normalMatrix;

layout(location = 0) in vec3 vertex;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 uv;
layout(location = 3) in vec3 color;

out vec4 GBufferNormal;
out vec4 GBufferVertex;
out vec3 GBufferTextureCoordinates;
out vec3 GBufferColor;

void main() {
    gl_Position = MVP * vec4(vertex, 1.0);

    GBufferNormal = vec4(normal, 1.0);
    GBufferVertex = vec4(vertex, 1.0);
    GBufferTextureCoordinates = uv;
    GBufferColor = color;
}
