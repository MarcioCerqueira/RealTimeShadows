#version 450 core

invariant gl_Position;

uniform mat4 MVP;
uniform mat4 MV;
uniform mat3 normalMatrix;
uniform mat4 lightMVP;

layout(location = 0) in vec3 vertex;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 uv;
layout(location = 3) in vec3 color;

out vec3 vPosObj;
out vec3 vNormalObj;
out vec3 vPosEye;
out vec3 vNormalEye;
out vec4 vShadowCoord;
out vec3 vTexCoord;
out vec3 vMeshColor;

void main() {
    vec4 objPos = vec4(vertex, 1.0);
    gl_Position = MVP * objPos;
    vPosObj = vertex;
    vNormalObj = normal;
    vPosEye = (MV * objPos).xyz;
    vNormalEye = normalMatrix * normal;
    vShadowCoord = lightMVP * objPos;
    vTexCoord = uv;
    vMeshColor = color;
}
