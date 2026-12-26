#version 450 core

layout(r32ui, binding = 0) uniform uimage2D leakMaskCurr;

in vec4 vLitColor;

layout(location = 0) out vec4 fragColor;

void main() {
    // Clear bit 2 (RS=0, lit) for pixels where the OptiX shadow ray reached the light source.
    imageAtomicAnd(leakMaskCurr, ivec2(gl_FragCoord.xy), ~4u);
    fragColor = vLitColor;
}
