#version 450 core

struct PreparedTri {
    vec4 v0;
    vec4 v1;
    vec4 v2;
    vec4 e0;
    vec4 e1;
    vec4 e2;
};

layout(std430, binding = 9) readonly buffer PreparedTris {
    PreparedTri preparedTris[];
};

out TriOut {
    flat uint triIdx;
}
vsOut;

void main() {
    uint triIdx = uint(gl_VertexID) / 3u;
    uint corner = uint(gl_VertexID) % 3u;

    vec4 v;
    if (corner == 0u) {
        v = preparedTris[triIdx].v0;
    } else if (corner == 1u) {
        v = preparedTris[triIdx].v1;
    } else {
        v = preparedTris[triIdx].v2;
    }

    vsOut.triIdx = triIdx;
    gl_Position = vec4(v.x, v.y, v.z * 2.0 - 1.0, 1.0);
}
