#version 450 core

uniform sampler2DArray shadowMapArray;
uniform sampler2DArray discontinuityMapArray;
uniform sampler2D vertexMap;
uniform sampler2D visibilityMap;
uniform mat4 lightMVPs[4];
uniform int shadowMapIndices[4];
uniform int windowWidth;
uniform int windowHeight;
uniform int quadTreeLevel;

in vec2 f_texcoord;

layout(location = 0) out vec4 fragOut0;
layout(location = 1) out vec4 fragOut1;

void main() {
    vec4 vertex = texture(vertexMap, f_texcoord);
    if (vertex.w == 0.0) {
        discard;
    }

    float shadow[4];
    int discontinuityCount = 0;

    for (int i = 0; i < 4; i++) {
        vec4 shadowCoord = lightMVPs[i] * vertex;
        float layer = float(shadowMapIndices[i]);
        if (shadowCoord.w <= 0.0) {
            shadow[i] = 1.0;
            continue;
        }
        shadowCoord /= shadowCoord.w;
        shadow[i] = (shadowCoord.z <= texture(shadowMapArray, vec3(shadowCoord.xy, layer)).z) ? 1.0 : 0.0;
        vec4 discontinuity = texture(discontinuityMapArray, vec3(f_texcoord, layer));
        if ((discontinuity.r + discontinuity.g) > 0.0) {
            discontinuityCount++;
        }
    }

    float sum = shadow[0] + shadow[1] + shadow[2] + shadow[3];
    float visibilityClassification = texture(visibilityMap, f_texcoord).r;

    if (discontinuityCount >= 2) {
        sum = 5.0;
    }

    if (quadTreeLevel == 0) {
        if (sum == 0.0 || sum == 4.0) {
            visibilityClassification = sum / 4.0;
        } else {
            visibilityClassification = 0.5;
        }
    } else {
        if ((visibilityClassification == 0.0 && sum != 0.0) || (visibilityClassification == 1.0 && sum != 4.0)) {
            visibilityClassification = 0.5;
        }
    }

    fragOut0 = vec4(sum, 0.0, 1.0, 1.0);
    fragOut1 = vec4(visibilityClassification, 0.0, 0.0, 1.0);
}
