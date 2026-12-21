#version 450 core

layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;

in int vLayer[];

void main() {
    int layer = vLayer[0];
    for (int i = 0; i < 3; i++) {
        gl_Layer = layer;
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
    EndPrimitive();
}
