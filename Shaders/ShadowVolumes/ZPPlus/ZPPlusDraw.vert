#version 450 core

layout(std430, binding = 0) readonly buffer OutVertices {
    vec4 vertices[];
};

uniform uint maxVertexCapacity;

void main() {
    uint vid = uint(gl_VertexID);
    if (vid >= maxVertexCapacity) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }
    gl_Position = vertices[vid];
}
