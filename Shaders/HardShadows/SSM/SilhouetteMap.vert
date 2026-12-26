#version 450 core

layout(location = 0) in vec3 vertex;

out vec3 vPos;

void main() {
    vPos = vertex;
}
