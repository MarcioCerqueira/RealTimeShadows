#version 450 core

layout(depth_greater) out float gl_FragDepth;

flat in uint gsTriId;
flat in vec2 gsZBounds;

uniform usampler2D spsmStdTriIdTex;

layout(location = 0) out uint outTriId;

void main() {
    // 2-layer conservative depth peeling: skip the triangle already stored in Pass A.
    if (gsTriId == texelFetch(spsmStdTriIdTex, ivec2(gl_FragCoord.xy), 0).r) {
        discard;
    }

    gl_FragDepth = max(gl_FragCoord.z, gsZBounds.x);
    outTriId = gsTriId;
}
