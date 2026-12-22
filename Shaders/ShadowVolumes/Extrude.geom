#version 450 core

layout(triangles) in;
layout(triangle_strip, max_vertices = 18) out;

in vec3 vPos[];
in vec3 vNormal[];

uniform mat4 MVP;
uniform vec3 lightPosition;

void emitTri(vec4 a, vec4 b, vec4 c) {
    gl_Position = MVP * a;
    EmitVertex();
    gl_Position = MVP * b;
    EmitVertex();
    gl_Position = MVP * c;
    EmitVertex();
    EndPrimitive();
}

void emitQuad(vec4 a, vec4 b, vec4 c, vec4 d) {
    gl_Position = MVP * a;
    EmitVertex();
    gl_Position = MVP * b;
    EmitVertex();
    gl_Position = MVP * c;
    EmitVertex();
    gl_Position = MVP * d;
    EmitVertex();
    EndPrimitive();
}

void main() {
    vec3 v0 = vPos[0];
    vec3 v1 = vPos[1];
    vec3 v2 = vPos[2];

    vec3 faceNormal = cross(v1 - v0, v2 - v0);
    if (dot(faceNormal, lightPosition - v0) <= 0.0) {
        return;
    }

    const float eps = 0.005;
    vec3 d0 = v0 - lightPosition;
    vec3 d1 = v1 - lightPosition;
    vec3 d2 = v2 - lightPosition;

    vec4 f0 = vec4(v0 + eps * normalize(d0), 1.0);
    vec4 f1 = vec4(v1 + eps * normalize(d1), 1.0);
    vec4 f2 = vec4(v2 + eps * normalize(d2), 1.0);

    vec4 e0 = vec4(d0, 0.0);
    vec4 e1 = vec4(d1, 0.0);
    vec4 e2 = vec4(d2, 0.0);

    // Front cap (CCW facing light = outward)
    emitTri(f0, f1, f2);
    // Back cap at homogeneous infinity (reversed winding = outward)
    emitTri(e0, e2, e1);
    // Three side quads (CCW outward)
    emitQuad(f0, e0, f1, e1);
    emitQuad(f1, e1, f2, e2);
    emitQuad(f2, e2, f0, e0);
}
