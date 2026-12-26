#version 450 core

layout(location = 0) out uint outTriId;

void main() {
    outTriId = uint(gl_PrimitiveID) + 1u;
}
