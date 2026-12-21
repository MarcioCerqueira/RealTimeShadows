#version 450 core

in vec4 position;

uniform int zNear;
uniform int zFar;

layout(location = 0) out vec4 fragColor;

float linearize(float depth) {
    float n = float(zNear);
    float f = float(zFar);
    return (2.0 * n) / (f + n - depth * (f - n));
}

void main() {
    float depth = position.z / position.w;
    depth = depth * 0.5 + 0.5;
    depth = linearize(depth);

    float c = 80.0;
    float exponential = exp(c * depth);
    fragColor = vec4(depth, exponential, exponential * depth, 0.0);
}
