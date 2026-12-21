#version 450 core

layout(std430, binding = 0) readonly buffer LightMvpBuffer {
    mat4 lightMVPs[];
};

layout(location = 0) in vec3 vertex;

out int vLayer;

void main() {
    gl_Position = lightMVPs[gl_InstanceID] * vec4(vertex, 1.0);
    vLayer = gl_InstanceID;
}
