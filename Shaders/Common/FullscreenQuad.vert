#version 450 core

out vec2 f_texcoord;

void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    gl_Position = vec4(pos, 0.0, 1.0);
    f_texcoord = pos * 0.5 + 0.5;
}
