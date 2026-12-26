#version 450 core

layout(std430, binding = 5) readonly buffer CellMaxZBits {
    uint cellMaxZBits[];
};

uniform int gridSize;

void main() {
    int ix = clamp(int(gl_FragCoord.x), 0, gridSize - 1);
    int iy = clamp(int(gl_FragCoord.y), 0, gridSize - 1);
    uint zBits = cellMaxZBits[uint(iy) * uint(gridSize) + uint(ix)];
    gl_FragDepth = (zBits == 0u) ? 0.0 : min(uintBitsToFloat(zBits) + 1e-4, 1.0);
}
