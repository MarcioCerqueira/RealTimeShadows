#version 450 core

layout(std430, binding = 2) readonly buffer HybridBoundaryPixels {
    uvec2 boundaryPixels[];
};

layout(std430, binding = 3) readonly buffer HybridBoundaryLitFlags {
    uint litFlags[];
};

uniform vec2 invResolution;

out vec4 vLitColor;

void main() {
    uint idx = uint(gl_VertexID);
    if (litFlags[idx] == 0u) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        vLitColor = vec4(0.0);
        return;
    }

    uvec2 entry = boundaryPixels[idx];
    float px = float(entry.x & 0xFFFFu);
    float py = float(entry.x >> 16u);
    vLitColor = unpackUnorm4x8(entry.y);
    gl_Position = vec4((px + 0.5) * invResolution.x * 2.0 - 1.0, (py + 0.5) * invResolution.y * 2.0 - 1.0, 0.0, 1.0);
}
