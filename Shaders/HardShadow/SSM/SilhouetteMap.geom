#version 450 core

layout(triangles_adjacency) in;
layout(triangle_strip, max_vertices = 12) out;

in vec3 vPos[];

uniform mat4 lightMVP;
uniform vec3 lightPosObj;
uniform vec2 shadowMapSize;

flat out vec2 vSegA;
flat out vec2 vSegB;
flat out vec2 vSegZ;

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

void emitSilhouetteQuad(vec3 a, vec3 b) {
    vec4 c0 = lightMVP * vec4(a, 1.0);
    vec4 c1 = lightMVP * vec4(b, 1.0);

    // Clip against the OpenGL near plane (z + w >= 0).
    float d0 = c0.z + c0.w;
    float d1 = c1.z + c1.w;
    if (d0 < 0.0 && d1 < 0.0) {
        return;
    }
    if (d0 < 0.0) {
        float t = d0 / (d0 - d1);
        c0 = mix(c0, c1, t);
    } else if (d1 < 0.0) {
        float t = d1 / (d1 - d0);
        c1 = mix(c1, c0, t);
    }

    if (c0.w <= 1e-6 || c1.w <= 1e-6) {
        return;
    }

    // Project into dual-grid silhouette-map texel space (shifted by -0.5 relative to depth map).
    vec2 p0 = (c0.xy / c0.w * 0.5 + 0.5) * shadowMapSize - vec2(0.5);
    vec2 p1 = (c1.xy / c1.w * 0.5 + 0.5) * shadowMapSize - vec2(0.5);
    float z0 = (c0.z / c0.w) * 0.5 + 0.5;
    float z1 = (c1.z / c1.w) * 0.5 + 0.5;

    // Frustum cull segments whose bounding box lies completely outside the silhouette map.
    vec2 segMin = min(p0, p1);
    vec2 segMax = max(p0, p1);
    if (segMax.x < -1.0 || segMax.y < -1.0 || segMin.x > shadowMapSize.x + 1.0 || segMin.y > shadowMapSize.y + 1.0) {
        return;
    }

    vec2 segVec = p1 - p0;
    float segLen = length(segVec);
    vec2 dir = (segLen > 1e-6) ? (segVec / segLen) : vec2(1.0, 0.0);
    vec2 perp = vec2(-dir.y, dir.x);

    const float kPad = 0.85;
    vec2 extDir = dir * kPad;
    vec2 extPerp = perp * kPad;

    vec2 q0 = p0 - extDir - extPerp;
    vec2 q1 = p0 - extDir + extPerp;
    vec2 q2 = p1 + extDir - extPerp;
    vec2 q3 = p1 + extDir + extPerp;

    vec2 invSize = 2.0 / shadowMapSize;

    vSegA = p0;
    vSegB = p1;
    vSegZ = vec2(z0, z1);
    gl_Position = vec4(q0 * invSize - 1.0, 0.0, 1.0);
    EmitVertex();

    vSegA = p0;
    vSegB = p1;
    vSegZ = vec2(z0, z1);
    gl_Position = vec4(q1 * invSize - 1.0, 0.0, 1.0);
    EmitVertex();

    vSegA = p0;
    vSegB = p1;
    vSegZ = vec2(z0, z1);
    gl_Position = vec4(q2 * invSize - 1.0, 0.0, 1.0);
    EmitVertex();

    vSegA = p0;
    vSegB = p1;
    vSegZ = vec2(z0, z1);
    gl_Position = vec4(q3 * invSize - 1.0, 0.0, 1.0);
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

    bool triFront = isFrontFacing(v0, v1, v2, lightPosObj);

    if (triFront) {
        if (!hasNeighbor(v0, v1, vPos[1]) || !isFrontFacing(v1, v0, vPos[1], lightPosObj)) {
            emitSilhouetteQuad(v0, v1);
        }
        if (!hasNeighbor(v1, v2, vPos[3]) || !isFrontFacing(v2, v1, vPos[3], lightPosObj)) {
            emitSilhouetteQuad(v1, v2);
        }
        if (!hasNeighbor(v2, v0, vPos[5]) || !isFrontFacing(v0, v2, vPos[5], lightPosObj)) {
            emitSilhouetteQuad(v2, v0);
        }
    } else {
        // Emit open-mesh boundary edges on back-facing triangles; shared silhouette edges are emitted once above.
        if (!hasNeighbor(v0, v1, vPos[1])) {
            emitSilhouetteQuad(v0, v1);
        }
        if (!hasNeighbor(v1, v2, vPos[3])) {
            emitSilhouetteQuad(v1, v2);
        }
        if (!hasNeighbor(v2, v0, vPos[5])) {
            emitSilhouetteQuad(v2, v0);
        }
    }
}
