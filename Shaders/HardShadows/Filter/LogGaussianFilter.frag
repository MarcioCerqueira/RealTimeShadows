#version 450 core

uniform sampler2D image;
uniform int width;
uniform int height;
uniform int order;
uniform int horizontal;
uniform int vertical;
uniform float kernel[25];

in vec2 f_texcoord;

layout(location = 0) out vec4 fragColor;

float log_conv(float x0, float X, float y0, float Y) {
    if (Y > X) {
        return Y + log(y0 + x0 * exp(X - Y));
    }
    return X + log(x0 + y0 * exp(Y - X));
}

vec4 blur(vec2 stepSize, vec2 center, vec2 dir) {
    int kernelCenter = order / 2;
    int kernelStep = -kernelCenter;

    float s0 = texture(image, center + dir * float(kernelStep) * stepSize).x;
    kernelStep++;
    float s1 = texture(image, center + dir * float(kernelStep) * stepSize).x;

    float sum = log_conv(kernel[0], s0, kernel[1], s1);

    for (int i = 2; i < order; i++) {
        kernelStep++;
        float si = texture(image, center + dir * float(kernelStep) * stepSize).x;
        sum = log_conv(1.0, sum, kernel[i], si);
    }

    return vec4(sum);
}

void main() {
    vec2 stepSize = vec2(1.0 / float(width), 1.0 / float(height));
    vec2 dir = vec2((horizontal != 0) ? 1.0 : 0.0, (vertical != 0) ? 1.0 : 0.0);
    fragColor = blur(stepSize, f_texcoord, dir);
}
