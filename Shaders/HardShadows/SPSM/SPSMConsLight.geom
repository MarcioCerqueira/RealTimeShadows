#version 450 core

layout(triangles) in;
layout(triangle_strip, max_vertices = 4) out;

uniform int spsmSize;

flat out uint gsTriId;
flat out vec2 gsZBounds;

void emitAabbQuad(vec2 aabbMin, vec2 aabbMax, float zEmit, uint triId, vec2 zBounds) {
    gsTriId = triId;
    gsZBounds = zBounds;
    gl_Position = vec4(aabbMin.x, aabbMin.y, zEmit, 1.0);
    EmitVertex();

    gsTriId = triId;
    gsZBounds = zBounds;
    gl_Position = vec4(aabbMax.x, aabbMin.y, zEmit, 1.0);
    EmitVertex();

    gsTriId = triId;
    gsZBounds = zBounds;
    gl_Position = vec4(aabbMin.x, aabbMax.y, zEmit, 1.0);
    EmitVertex();

    gsTriId = triId;
    gsZBounds = zBounds;
    gl_Position = vec4(aabbMax.x, aabbMax.y, zEmit, 1.0);
    EmitVertex();

    EndPrimitive();
}

void emitPassthroughTriangle(uint triId, vec2 zBounds) {
    for (int i = 0; i < 3; ++i) {
        gsTriId = triId;
        gsZBounds = zBounds;
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
    EndPrimitive();
}

void main() {
    uint triId = uint(gl_PrimitiveIDIn) + 1u;

    vec4 c0 = gl_in[0].gl_Position;
    vec4 c1 = gl_in[1].gl_Position;
    vec4 c2 = gl_in[2].gl_Position;

    bool anyClipped = (c0.w <= 1e-6) || (c1.w <= 1e-6) || (c2.w <= 1e-6);
    if (anyClipped) {
        float validMax = 0.0;
        bool anyValid = false;
        vec4 cs[3] = vec4[3](c0, c1, c2);
        for (int i = 0; i < 3; ++i) {
            if (cs[i].w > 1e-6) {
                validMax = max(validMax, clamp((cs[i].z / cs[i].w) * 0.5 + 0.5, 0.0, 1.0));
                anyValid = true;
            }
        }
        vec2 zBounds = vec2(0.0, anyValid ? max(validMax, 1.0) : 1.0);
        emitPassthroughTriangle(triId, zBounds);
        return;
    }

    vec3 p0 = c0.xyz / c0.w;
    vec3 p1 = c1.xyz / c1.w;
    vec3 p2 = c2.xyz / c2.w;

    float z0 = clamp(p0.z * 0.5 + 0.5, 0.0, 1.0);
    float z1 = clamp(p1.z * 0.5 + 0.5, 0.0, 1.0);
    float z2 = clamp(p2.z * 0.5 + 0.5, 0.0, 1.0);
    vec2 zBounds = vec2(min(z0, min(z1, z2)), max(z0, max(z1, z2)));

    vec2 halfTexel = vec2(1.05 / float(spsmSize));
    vec2 triMin = min(p0.xy, min(p1.xy, p2.xy));
    vec2 triMax = max(p0.xy, max(p1.xy, p2.xy));
    vec2 aabbMin = triMin - halfTexel;
    vec2 aabbMax = triMax + halfTexel;
    float zMinNdc = min(p0.z, min(p1.z, p2.z));

    vec2 span = triMax - triMin;
    float fourTexels = 4.0 * (2.0 / float(spsmSize));
    if (span.x <= fourTexels || span.y <= fourTexels) {
        emitAabbQuad(aabbMin, aabbMax, zMinNdc, triId, zBounds);
        return;
    }

    vec2 a = p0.xy;
    vec2 b = p1.xy;
    vec2 c = p2.xy;
    float za = p0.z;
    float zb = p1.z;
    float zc = p2.z;

    float area = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
    if (abs(area) <= 1e-8) {
        emitAabbQuad(aabbMin, aabbMax, zMinNdc, triId, zBounds);
        return;
    }

    if (area < 0.0) {
        vec2 tmp = b;
        b = c;
        c = tmp;
        float zTmp = zb;
        zb = zc;
        zc = zTmp;
    }

    vec2 e0 = b - a;
    vec2 e1 = c - b;
    vec2 e2 = a - c;
    float l0 = length(e0);
    float l1 = length(e1);
    float l2 = length(e2);
    if (l0 <= 1e-7 || l1 <= 1e-7 || l2 <= 1e-7) {
        emitAabbQuad(aabbMin, aabbMax, zMinNdc, triId, zBounds);
        return;
    }

    // Outward normals for CCW triangle edges.
    vec2 n0 = vec2(e0.y, -e0.x) / l0;
    vec2 n1 = vec2(e1.y, -e1.x) / l1;
    vec2 n2 = vec2(e2.y, -e2.x) / l2;

    float d0 = dot(n0, a) + dot(abs(n0), halfTexel);
    float d1 = dot(n1, b) + dot(abs(n1), halfTexel);
    float d2 = dot(n2, c) + dot(abs(n2), halfTexel);

    float det0 = n2.x * n0.y - n2.y * n0.x;
    float det1 = n0.x * n1.y - n0.y * n1.x;
    float det2 = n1.x * n2.y - n1.y * n2.x;
    if (abs(det0) < 1e-4 || abs(det1) < 1e-4 || abs(det2) < 1e-4) {
        emitAabbQuad(aabbMin, aabbMax, zMinNdc, triId, zBounds);
        return;
    }

    vec2 q0 = vec2(d2 * n0.y - n2.y * d0, n2.x * d0 - d2 * n0.x) / det0;
    vec2 q1 = vec2(d0 * n1.y - n0.y * d1, n0.x * d1 - d0 * n1.x) / det1;
    vec2 q2 = vec2(d1 * n2.y - n1.y * d2, n1.x * d2 - d1 * n2.x) / det2;

    vec2 limitMin = aabbMin - halfTexel;
    vec2 limitMax = aabbMax + halfTexel;
    if (any(lessThan(q0, limitMin)) || any(greaterThan(q0, limitMax)) || any(lessThan(q1, limitMin)) ||
        any(greaterThan(q1, limitMax)) || any(lessThan(q2, limitMin)) || any(greaterThan(q2, limitMax))) {
        emitAabbQuad(aabbMin, aabbMax, zMinNdc, triId, zBounds);
        return;
    }

    gsTriId = triId;
    gsZBounds = zBounds;
    gl_Position = vec4(q0, max(za, zMinNdc), 1.0);
    EmitVertex();

    gsTriId = triId;
    gsZBounds = zBounds;
    gl_Position = vec4(q1, max(zb, zMinNdc), 1.0);
    EmitVertex();

    gsTriId = triId;
    gsZBounds = zBounds;
    gl_Position = vec4(q2, max(zc, zMinNdc), 1.0);
    EmitVertex();

    EndPrimitive();
}
