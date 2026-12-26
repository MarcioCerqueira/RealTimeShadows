#version 450 core

uniform sampler2D image;
uniform int width;
uniform int height;
uniform int order;
uniform int horizontal;
uniform int vertical;
uniform float kernel[33];

in vec2 f_texcoord;

layout(location = 0) out vec4 fragColor;

vec4 blur(vec2 stepSize, vec2 center, vec2 dir) {
    vec4 sum = vec4(0.0);
    int kernelCenter = order / 2;

    for (int tap = -kernelCenter; tap <= kernelCenter; tap++) {
        sum += texture(image, center + dir * float(tap) * stepSize) * kernel[kernelCenter + tap];
    }

    return sum;
}

void main() {
    vec2 stepSize = vec2(1.0 / float(width), 1.0 / float(height));
    vec2 dir = vec2(float(horizontal), float(vertical));
    fragColor = blur(stepSize, f_texcoord, dir);
}
