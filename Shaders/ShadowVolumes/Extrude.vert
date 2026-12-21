#version 450 core

layout(location = 0) in vec3 vertex;
layout(location = 1) in vec3 normal;

out vec3 vPos;
out vec3 vNormal;

void main() {
    vPos = vertex;
    vNormal = normal;
}
