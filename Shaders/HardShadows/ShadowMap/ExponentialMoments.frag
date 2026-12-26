#version 450 core

in vec4 position;

uniform float zNear;
uniform float zFar;
uniform float lightDepthMin;
uniform float lightDepthMax;

layout(location = 0) out vec4 fragColor;

float linearizeLightTight(float depth) {
    float zNdc = 2.0 * depth - 1.0;
    float eyeZ = (2.0 * zNear * zFar) / (zFar + zNear - zNdc * (zFar - zNear));
    return clamp((eyeZ - lightDepthMin) / max(lightDepthMax - lightDepthMin, 1e-4), 0.0, 1.0);
}

void main() {
    float depth = position.z / position.w;
    depth = depth * 0.5 + 0.5;
    depth = linearizeLightTight(depth);

    // Lauritzen & McCool (2008) EVSM4 dual exponential warp
    float z = 2.0 * depth - 1.0;
    float wPos = exp(40.0 * z);
    float wNeg = -exp(-40.0 * z);

    fragColor = vec4(wPos, wPos * wPos, wNeg, wNeg * wNeg);
}
