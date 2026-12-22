#version 450 core

uniform sampler2D image;
uniform int width;
uniform int height;

in vec2 f_texcoord;

layout(location = 0) out vec4 fragColor;

void main() {
    float sum = texture(image, f_texcoord.st).r;
    if (sum < 0.99 || sum > 3.01) {
        discard;
    }

    vec2 stepSize = vec2(1.0 / float(width), 1.0 / float(height));
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            float neighbourSum = texture(image, f_texcoord + vec2(float(x), float(y)) * stepSize).r;
            if (sum != neighbourSum) {
                discard;
            }
        }
    }

    fragColor = vec4(sum, 0.0, 0.0, 0.0);
}
