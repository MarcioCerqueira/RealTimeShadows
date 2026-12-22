#version 450 core

uniform sampler2DArray shadowMapArray;
uniform sampler2D vertexMap;
uniform mat4 lightMVPs[4];
uniform int shadowMapIndices[4];

in vec2 f_texcoord;

layout(location = 0) out vec4 fragColor;

void main() {
    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.w == 0.0) {
        discard;
    }

    float shadow[4];
    for (int i = 0; i < 4; i++) {
        vec4 shadowCoord = lightMVPs[i] * vertex;
        if (shadowCoord.w <= 0.0) {
            shadow[i] = 1.0;
            continue;
        }
        shadowCoord /= shadowCoord.w;
        shadow[i] =
            (shadowCoord.z <= texture(shadowMapArray, vec3(shadowCoord.xy, float(shadowMapIndices[i]))).z) ? 1.0 : 0.0;
    }

    fragColor = vec4(shadow[0] + shadow[1] + shadow[2] + shadow[3], 0.0, 1.0, 1.0);
}
