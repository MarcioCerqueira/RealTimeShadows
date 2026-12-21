#version 450 core

uniform mat4 MVP;

layout(location = 0) in vec3 vertex;

out vec4 position;

void main() {
    vec4 clipPos = MVP * vec4(vertex, 1.0);
    gl_Position = clipPos;
    position = clipPos;
}
