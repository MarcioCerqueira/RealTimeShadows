#version 450 core

uniform sampler2D image;
uniform sampler2D vertexMap;
uniform mat4 MV;
uniform float shadowIntensity;
uniform float fov;
uniform int width;
uniform int height;
uniform int order;
uniform int horizontal;
uniform int vertical;
uniform float zNear;
uniform float zFar;

in vec2 f_texcoord;

layout(location = 0) out vec4 fragColor;

float linearize(float depth) {
    float zNdc = 2.0 * depth - 1.0;
    float eyeZ = (2.0 * zNear * zFar) / (zFar + zNear - zNdc * (zFar - zNear));
    return eyeZ / zFar;
}

float adjustColor(float centralColor, float currentColor, float centralDepth, float currentDepth) {
    if (currentColor == 0.0) {
        return centralColor;
    } else if (abs(linearize(currentDepth) - linearize(centralDepth)) >= 0.0025) {
        return centralColor;
    } else if (currentColor <= shadowIntensity && centralColor == 1.0) {
        return centralColor;
    } else if (currentColor == 1.0 && centralColor <= shadowIntensity) {
        return centralColor;
    } else {
        return currentColor;
    }
}

vec4 blur(vec2 stepSize, vec2 center, vec2 dir, vec4 vertex) {
    vec4 color = texture(image, center);
    int count = 0;
    float sum = 0.0;

    float deye = -(MV * vertex).z;
    float dscreen = 1.0 / (2.0 * tan(radians(fov) * 0.5));
    float scaleFactor = 1.5;
    float kernelCenter = clamp((dscreen * float(order) * scaleFactor) / max(deye * 2.0, 1e-4), 0.0, 16.0);

    for (float tap = -kernelCenter; tap <= kernelCenter; tap += 1.0) {
        vec4 currentColor = texture(image, center + dir * tap * stepSize);
        currentColor.r = adjustColor(color.r, currentColor.r, color.g, currentColor.g);
        sum += currentColor.r;
        count++;
    }

    sum /= float(max(count, 1));
    return vec4(sum, color.g, 0.0, 0.0);
}

void main() {
    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.w == 0.0) {
        discard;
    }

    vec2 stepSize = vec2(1.0 / float(width), 1.0 / float(height));
    vec2 dir = vec2(float(horizontal), float(vertical));
    fragColor = blur(stepSize, f_texcoord, dir, vertex);
}
