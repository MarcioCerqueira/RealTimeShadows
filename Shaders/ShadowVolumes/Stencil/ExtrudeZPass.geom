#version 450 core

layout(triangles_adjacency) in;
layout(triangle_strip, max_vertices = 12) out;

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

void emitEdgeQuad(vec3 a, vec3 b) {
    const float eps = 0.005;
    vec3 da = a - lightPosition;
    vec3 db = b - lightPosition;
    vec4 fa = vec4(a + eps * da * inversesqrt(max(dot(da, da), 1e-12)), 1.0);
    vec4 fb = vec4(b + eps * db * inversesqrt(max(dot(db, db), 1e-12)), 1.0);

    gl_Position = MVP * fa;
    EmitVertex();
    gl_Position = MVP * vec4(da, 0.0);
    EmitVertex();
    gl_Position = MVP * fb;
    EmitVertex();
    gl_Position = MVP * vec4(db, 0.0);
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

    bool sil0 = !hasNeighbor(v0, v1, vPos[1]) || (isFrontFacing(v1, v0, vPos[1], lightPosition) != triFront);
    bool sil1 = !hasNeighbor(v1, v2, vPos[3]) || (isFrontFacing(v2, v1, vPos[3], lightPosition) != triFront);
    bool sil2 = !hasNeighbor(v2, v0, vPos[5]) || (isFrontFacing(v0, v2, vPos[5], lightPosition) != triFront);

    if (!(sil0 || sil1 || sil2)) {
        return;
    }

    if (triFront) {
        if (sil0) {
            emitEdgeQuad(v0, v1);
        }
        if (sil1) {
            emitEdgeQuad(v1, v2);
        }
        if (sil2) {
            emitEdgeQuad(v2, v0);
        }
    } else {
        if (sil0) {
            emitEdgeQuad(v1, v0);
        }
        if (sil1) {
            emitEdgeQuad(v2, v1);
        }
        if (sil2) {
            emitEdgeQuad(v0, v2);
        }
    }
}
