#version 450 core

layout(std430, binding = 3) readonly buffer BoundaryPixels {
    uint boundaryPixels[];
};

uniform int windowWidth;
uniform int windowHeight;

flat out ivec2 vPx;

void main() {
    uint packedPx = boundaryPixels[gl_VertexID];
    ivec2 px = ivec2(int(packedPx & 0xFFFFu), int(packedPx >> 16u));
    vPx = px;
    vec2 ndc = ((vec2(px) + 0.5) / vec2(float(windowWidth), float(windowHeight))) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
