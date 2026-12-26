#version 450 core

layout(std430, binding = 0) readonly buffer SPSMParams {
    uint minTanXBits;
    uint maxTanXBits;
    uint minTanYBits;
    uint maxTanYBits;
    uint maxRecvEyeZBits;
    uint validSampleCount;
    uint pad0;
    uint pad1;
    uint drawCount;
    uint drawInstanceCount;
    uint drawFirst;
    uint drawBaseInstance;
    mat4 lightProj;
    mat4 lightMVP;
    float lightNear;
    float lightFar;
    float pad2;
    float pad3;
}
spsm;

layout(location = 0) in vec3 vertex;

void main() {
    gl_Position = spsm.lightMVP * vec4(vertex, 1.0);
}
