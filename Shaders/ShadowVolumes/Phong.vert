#version 450 core

invariant gl_Position;

uniform mat4 MVP;
uniform mat4 MV;
uniform mat3 normalMatrix;
uniform vec3 lightPosition;
uniform vec3 cameraPosition;
uniform int useHomogeneousCoordinates;

layout(location = 0) in vec3 vertex;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 uv;
layout(location = 3) in vec3 color;

out vec3 N;
out vec3 v;
out vec3 meshColor;
out vec3 uvTexture;

void main() {
    v = vec3(MV * vec4(vertex, 1.0));
    N = normalize(normalMatrix * normal);
    gl_Position = MVP * vec4(vertex, 1.0);

    meshColor = color;
    uvTexture = uv;
}
