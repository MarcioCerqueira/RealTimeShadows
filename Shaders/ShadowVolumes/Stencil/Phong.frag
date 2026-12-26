#version 450 core

uniform sampler2D texture0;
uniform sampler2D texture1;
uniform sampler2D texture2;
uniform usampler2D stencilMap;
uniform vec3 lightPosition;
uniform vec3 cameraPosition;
uniform float shadowIntensity;
uniform int useTextureForColoring;
uniform int useMeshColor;

in vec3 uvTexture;
in vec3 meshColor;
in vec3 N;
in vec3 v;

layout(location = 0) out vec4 fragColor;

void main() {
    vec4 light_ambient = vec4(0.4, 0.4, 0.4, 1.0);
    vec4 light_specular = vec4(0.25, 0.25, 0.25, 1.0);
    vec4 light_diffuse = vec4(0.5, 0.5, 0.5, 1.0);
    float shininess = 10.0;

    vec3 norm = normalize(N);
    vec3 L = normalize(lightPosition.xyz - v);
    vec3 shadowN = gl_FrontFacing ? norm : -norm;

    uint stencilVal = texelFetch(stencilMap, ivec2(gl_FragCoord.xy), 0).r;
    float shadowFactor = (dot(shadowN, L) <= 0.0 || stencilVal != 0u) ? shadowIntensity : 1.0;
    float specShadow = shadowFactor - shadowIntensity;

    vec3 E = normalize(-v);
    vec3 R = normalize(-reflect(L, norm));

    vec4 Iamb = light_ambient;
    vec4 Idiff = light_diffuse * max(dot(norm, L), 0.0);
    vec4 Ispec = specShadow * light_specular * pow(max(dot(R, E), 0.0), 0.3 * shininess);

    vec4 sceneColor;
    if (useTextureForColoring == 1) {
        if (uvTexture.b > 0.99 && uvTexture.b < 1.001) {
            sceneColor = texture(texture0, uvTexture.rg);
        } else if (uvTexture.b > 1.999 && uvTexture.b < 2.001) {
            sceneColor = texture(texture1, uvTexture.rg);
        } else if (uvTexture.b > 2.999 && uvTexture.b < 3.001) {
            sceneColor = texture(texture2, uvTexture.rg);
        } else {
            sceneColor = vec4(meshColor, 1.0);
        }
    } else if (useMeshColor == 1) {
        sceneColor = vec4(meshColor, 1.0);
    } else {
        sceneColor = vec4(0.04, 0.04, 0.04, 1.0);
    }

    fragColor = shadowFactor * sceneColor * (Idiff + Ispec + Iamb);
}
