#version 450 core

layout(triangles) in;
layout(triangle_strip, max_vertices = 12) out;

in vec3 vPos[];
in vec3 vNormal[];

uniform mat4 MVP;
uniform vec3 lightPosition;
uniform float infinity;

void emitQuad(vec3 a, vec3 b, vec3 c, vec3 d) {
    gl_Position = MVP * vec4(a, 1.0);
    EmitVertex();
    gl_Position = MVP * vec4(b, 1.0);
    EmitVertex();
    gl_Position = MVP * vec4(c, 1.0);
    EmitVertex();
    gl_Position = MVP * vec4(d, 1.0);
    EmitVertex();
    EndPrimitive();
}

void main() {
    vec3 avgNormal = (vNormal[0] + vNormal[1] + vNormal[2]) / 3.0;
    bool frontFacing = dot(avgNormal, lightPosition) >= 0.0;

    vec3 v0 = vPos[0];
    vec3 v1 = vPos[1];
    vec3 v2 = vPos[2];
    vec3 e0 = (v0 - lightPosition) * infinity;
    vec3 e1 = (v1 - lightPosition) * infinity;
    vec3 e2 = (v2 - lightPosition) * infinity;

    if (frontFacing) {
        emitQuad(v0, e0, v1, e1);
        emitQuad(v1, e1, v2, e2);
        emitQuad(v2, e2, v0, e0);
    } else {
        emitQuad(e0, v0, e1, v1);
        emitQuad(e1, v1, e2, v2);
        emitQuad(e2, v2, e0, v0);
    }
}
