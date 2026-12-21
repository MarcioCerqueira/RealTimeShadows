#version 450 core

in vec3 N;
in vec3 v;

uniform vec3 lightPosition;
uniform vec3 cameraPosition;

layout(location = 0) out vec4 fragColor;

void main() {
    fragColor = vec4(0.04, 0.04, 0.04, 1.0);
}
