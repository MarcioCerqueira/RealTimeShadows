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

    vec2 moment;
    moment.x = depth;
    moment.y = depth * depth;

    float dx = dFdx(depth);
    float dy = dFdy(depth);
    moment.y += 0.25 * (dx * dx + dy * dy);

    fragColor = vec4(moment.x, moment.y, depth, 1.0);
}
