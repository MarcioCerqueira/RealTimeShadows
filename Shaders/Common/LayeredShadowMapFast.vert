#version 450 core
#extension GL_ARB_shader_viewport_layer_array : require

layout(std430, binding = 0) readonly buffer LightMvpBuffer {
    mat4 lightMVPs[];
};

layout(location = 0) in vec3 vertex;
uniform int baseLayer;

void main() {
    int layer = baseLayer + gl_InstanceID;
    gl_Position = lightMVPs[layer] * vec4(vertex, 1.0);
    gl_Layer = layer;
}
