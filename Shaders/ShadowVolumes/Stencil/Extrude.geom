#version 450 core

layout(triangles_adjacency) in;
layout(triangle_strip, max_vertices = 18) out;

in vec3 vPos[];

uniform mat4 MVP;
uniform vec3 lightPosition;

bool lessPos(vec3 p, vec3 q) {
    if (p.x != q.x) {
        return p.x < q.x;
    }
    if (p.y != q.y) {
        return p.y < q.y;
    }
    return p.z < q.z;
}

bool isFrontFacing(vec3 a, vec3 b, vec3 c, vec3 lightPos) {
    if (a == b || b == c || c == a) {
        return false;
    }
    vec3 p0 = a;
    vec3 p1 = b;
    vec3 p2 = c;
    if (lessPos(b, p0) && lessPos(b, c)) {
        p0 = b;
        p1 = c;
        p2 = a;
    } else if (lessPos(c, p0) && lessPos(c, b)) {
        p0 = c;
        p1 = a;
        p2 = b;
    }
    vec3 faceNormal = cross(p1 - p0, p2 - p0);
    return dot(faceNormal, lightPos - p0) > 0.0;
}

bool hasNeighbor(vec3 a, vec3 b, vec3 opp) {
    return opp != a && opp != b;
}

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
    vec3 v1 = vPos[2];
    vec3 v2 = vPos[4];

    if (v0 == v1 || v1 == v2 || v2 == v0) {
        return;
    }

    bool triFront = isFrontFacing(v0, v1, v2, lightPosition);

    const float eps = 0.005;
    vec3 d0 = v0 - lightPosition;
    vec3 d1 = v1 - lightPosition;
    vec3 d2 = v2 - lightPosition;

    vec4 f0 = vec4(v0 + eps * d0 * inversesqrt(max(dot(d0, d0), 1e-12)), 1.0);
    vec4 f1 = vec4(v1 + eps * d1 * inversesqrt(max(dot(d1, d1), 1e-12)), 1.0);
    vec4 f2 = vec4(v2 + eps * d2 * inversesqrt(max(dot(d2, d2), 1e-12)), 1.0);

    vec4 e0 = vec4(d0, 0.0);
    vec4 e1 = vec4(d1, 0.0);
    vec4 e2 = vec4(d2, 0.0);

    bool emit0 = !hasNeighbor(v0, v1, vPos[1]) || (isFrontFacing(v1, v0, vPos[1], lightPosition) != triFront);
    bool emit1 = !hasNeighbor(v1, v2, vPos[3]) || (isFrontFacing(v2, v1, vPos[3], lightPosition) != triFront);
    bool emit2 = !hasNeighbor(v2, v0, vPos[5]) || (isFrontFacing(v0, v2, vPos[5], lightPosition) != triFront);

    if (triFront) {
        // Front cap (CCW facing light = outward)
        emitTri(f0, f1, f2);
        // Back cap at homogeneous infinity (reversed winding = outward)
        emitTri(e0, e2, e1);
        // Side quads only on silhouette or boundary edges (CCW outward)
        if (emit0) {
            emitQuad(f0, e0, f1, e1);
        }
        if (emit1) {
            emitQuad(f1, e1, f2, e2);
        }
        if (emit2) {
            emitQuad(f2, e2, f0, e0);
        }
    } else {
        // Double-sided reversed winding (v0, v2, v1) so caps and quads face outward
        emitTri(f0, f2, f1);
        emitTri(e0, e1, e2);
        if (emit0) {
            emitQuad(f1, e1, f0, e0);
        }
        if (emit1) {
            emitQuad(f2, e2, f1, e1);
        }
        if (emit2) {
            emitQuad(f0, e0, f2, e2);
        }
    }
}
