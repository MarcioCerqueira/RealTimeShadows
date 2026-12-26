#version 450 core

uniform sampler2D shadowMap;
uniform vec2 shadowMapStep;

flat in vec2 vSegA;
flat in vec2 vSegB;
flat in vec2 vSegZ;

layout(location = 0) out vec2 outSilhouette;

bool insideExpandedSquare(vec2 p, float eps) {
    return p.x >= -eps && p.x <= 1.0 + eps && p.y >= -eps && p.y <= 1.0 + eps;
}

void main() {
    ivec2 cell = ivec2(floor(gl_FragCoord.xy));
    vec2 a = vSegA - vec2(cell);
    vec2 b = vSegB - vec2(cell);
    vec2 d = b - a;

    // Enlarged clipping square (Sen et al. 2003, Sec. 3.1) preserves 4-connectedness near texel corners.
    const float kEps = 0.02;
    bool aIn = insideExpandedSquare(a, kEps);
    bool bIn = insideExpandedSquare(b, kEps);

    float t = 0.0;
    if (aIn && bIn) {
        t = 0.5;
    } else if (aIn) {
        t = 0.0;
    } else if (bIn) {
        t = 1.0;
    } else {
        // Intersect segment P(t) = a + t*d (t in [0, 1]) with the two texel diagonals (y = x and x + y = 1).
        bool hit1 = false;
        float t1 = 0.0;
        float denom1 = d.y - d.x;
        if (abs(denom1) > 1e-7) {
            t1 = (a.x - a.y) / denom1;
            float x1 = a.x + t1 * d.x;
            hit1 = (t1 >= 0.0 && t1 <= 1.0 && x1 >= -kEps && x1 <= 1.0 + kEps);
        }

        bool hit2 = false;
        float t2 = 0.0;
        float denom2 = d.x + d.y;
        if (abs(denom2) > 1e-7) {
            t2 = (1.0 - a.x - a.y) / denom2;
            float x2 = a.x + t2 * d.x;
            hit2 = (t2 >= 0.0 && t2 <= 1.0 && x2 >= -kEps && x2 <= 1.0 + kEps);
        }

        if (hit1 && hit2) {
            t = 0.5 * (t1 + t2);
        } else if (hit1) {
            t = t1;
        } else if (hit2) {
            t = t2;
        } else {
            discard;
        }
    }

    vec2 pt = clamp(a + t * d, vec2(0.0), vec2(1.0));
    float zPt = mix(vSegZ.x, vSegZ.y, t);

    // 4-corner visibility test against the dual-grid depth map (Sen et al. 2003, Sec. 3.1).
    vec2 gatherUV = (vec2(cell) + vec2(1.0)) * shadowMapStep;
    vec4 cornerDepths = textureGather(shadowMap, gatherUV, 0);
    float maxCorner = max(max(cornerDepths.x, cornerDepths.y), max(cornerDepths.z, cornerDepths.w));
    if (zPt > maxCorner + 1e-5) {
        discard;
    }

    // Hardware GL_LESS depth test keeps the closest visible silhouette when multiple cross one texel.
    gl_FragDepth = zPt;
    outSilhouette = pt;
}
