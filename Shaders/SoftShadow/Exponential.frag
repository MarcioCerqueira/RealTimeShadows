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

    const float c = 12.0;
    float eNeg = exp(-c * depth);
    float wNeg = -eNeg;
    float dx = dFdx(wNeg);
    float dy = dFdy(wNeg);
    float wNeg2 = wNeg * wNeg + 0.25 * (dx * dx + dy * dy);
    float ePos = exp(c * (depth - 1.0));
    fragColor = vec4(wNeg, wNeg2, depth * eNeg, ePos);
}
