#version 450 core

layout(location = 0) in vec3 vertex;

uniform mat4 lightMV;
uniform mat4 lightP;
uniform float lFar;

void main() {
    vec4 lightEye = lightMV * vec4(vertex, 1.0);
    gl_ClipDistance[0] = lFar + lightEye.z;
    gl_ClipDistance[1] = -lightEye.z - 1e-4;
    gl_Position = lightP * lightEye;
}
