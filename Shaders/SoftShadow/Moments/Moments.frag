#version 450 core

in vec4 position;

uniform float zNear;
uniform float zFar;
uniform float lightDepthMin;
uniform float lightDepthMax;
uniform int SAVSM;
uniform int VSSM;
uniform int MSSM;
uniform vec4 momentTranslationVector;
uniform mat4 momentRotationMatrix;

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

    vec4 moment;
    moment.x = depth;
    moment.y = depth * depth;

    if (SAVSM == 1 || VSSM == 1) {
        float dx = dFdx(depth);
        float dy = dFdy(depth);
        moment.y += 0.25 * (dx * dx + dy * dy);
        moment.z = 0.0;
        moment.w = 1.0;
    } else {
        moment.z = depth * depth * depth;
        moment.w = depth * depth * depth * depth;
        moment = momentRotationMatrix * moment + momentTranslationVector;
    }

    fragColor = moment;
}
