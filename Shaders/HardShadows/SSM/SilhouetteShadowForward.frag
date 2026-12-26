#version 450 core

layout(early_fragment_tests) in;

uniform sampler2D shadowMap;
uniform sampler2D silhouetteMap;
uniform sampler2D texture0;
uniform sampler2D texture1;
uniform sampler2D texture2;
uniform int useTextureForColoring;
uniform int useMeshColor;
uniform vec3 lightPosition;
uniform float shadowIntensity;
uniform int shadowMapWidth;
uniform int shadowMapHeight;
uniform vec2 shadowMapStep;

in vec3 vPosEye;
in vec3 vNormalEye;
in vec4 vShadowCoord;
in vec3 vTexCoord;
in vec3 vMeshColor;

layout(location = 0) out vec4 fragColor;

float cross2(vec2 a, vec2 b) {
    return a.x * b.y - a.y * b.x;
}

vec2 fetchSil(ivec2 c) {
    if (c.x < 0 || c.y < 0 || c.x >= shadowMapWidth || c.y >= shadowMapHeight) {
        return vec2(0.5);
    }
    return texelFetch(silhouetteMap, c, 0).rg;
}

vec4 computeAlbedo() {
    if (useTextureForColoring == 1) {
        if (vTexCoord.b > 0.99 && vTexCoord.b < 1.001) {
            return texture(texture0, vTexCoord.rg);
        } else if (vTexCoord.b > 1.999 && vTexCoord.b < 2.001) {
            return texture(texture1, vTexCoord.rg);
        } else if (vTexCoord.b > 2.999 && vTexCoord.b < 3.001) {
            return texture(texture2, vTexCoord.rg);
        }
        return vec4(vMeshColor, 1.0);
    } else if (useMeshColor == 1) {
        return vec4(vMeshColor, 1.0);
    }
    return vec4(0.04, 0.04, 0.04, 1.0);
}

vec4 shadePhong(vec3 posEye, vec3 normalEye, vec3 L, float shadow) {
    const vec4 lightAmbient = vec4(0.4, 0.4, 0.4, 1.0);
    const vec4 lightDiffuse = vec4(0.5, 0.5, 0.5, 1.0);
    const vec4 lightSpecular = vec4(0.25, 0.25, 0.25, 1.0);
    float specShadow = shadow - shadowIntensity;

    vec3 E = normalize(-posEye);
    vec3 R = normalize(-reflect(L, normalEye));

    vec4 Idiff = lightDiffuse * max(dot(normalEye, L), 0.0);
    vec4 Ispec = specShadow * lightSpecular * pow(max(dot(R, E), 0.0), 3.0);
    return shadow * computeAlbedo() * (Idiff + Ispec + lightAmbient);
}

void main() {
    // Evaluate screen-space shadow-coordinate derivatives in uniform control flow before branching.
    vec3 sc = (vShadowCoord.w > 0.0) ? (vShadowCoord.xyz / vShadowCoord.w) : vec3(0.0);
    vec3 dscdx = dFdx(sc);
    vec3 dscdy = dFdy(sc);

    vec3 N = normalize(vNormalEye);
    vec3 L = normalize(lightPosition - vPosEye);
    vec3 shadowN = gl_FrontFacing ? N : -N;
    float nDotL = dot(shadowN, L);
    float shadow = (nDotL <= 0.0) ? shadowIntensity : 1.0;

    if (shadow == 1.0 && vShadowCoord.w > 0.0 && sc.z < 1.0 && all(greaterThanEqual(sc.xy, vec2(0.0))) &&
        all(lessThanEqual(sc.xy, vec2(1.0)))) {
        // Dual-grid alignment: depth texel centers sit at the 4 corners of each silhouette-map texel.
        vec2 sPos = sc.xy * vec2(float(shadowMapWidth), float(shadowMapHeight)) - vec2(0.5);
        ivec2 cell = ivec2(floor(sPos));
        vec2 f = sPos - vec2(cell);

        // OpenGL textureGather order: .x = (0,1) TL/Q1, .y = (1,1) TR/Q2, .z = (1,0) BR/Q4, .w = (0,0) BL/Q3.
        vec2 gatherUV = (vec2(cell) + vec2(1.0)) * shadowMapStep;
        vec4 cornerDepths = textureGather(shadowMap, gatherUV, 0);

        // Clamped receiver-plane depth-slope offset avoids false corner disagreement on slanted surfaces.
        vec2 dzdTexel = vec2(0.0);
        float det = dscdx.x * dscdy.y - dscdx.y * dscdy.x;
        if (abs(det) > 1e-12 && nDotL > 0.05) {
            float invDet = 1.0 / det;
            vec2 dzduv =
                vec2(dscdy.y * dscdx.z - dscdx.y * dscdy.z, -dscdy.x * dscdx.z + dscdx.x * dscdy.z) * invDet;
            vec2 candidate = dzduv * shadowMapStep;
            if (all(lessThanEqual(abs(candidate), vec2(0.005)))) {
                dzdTexel = clamp(candidate, vec2(-0.002), vec2(0.002));
            }
        }

        vec4 zCorners = vec4(sc.z + dot(dzdTexel, vec2(0.0, 1.0) - f), sc.z + dot(dzdTexel, vec2(1.0, 1.0) - f),
                             sc.z + dot(dzdTexel, vec2(1.0, 0.0) - f), sc.z + dot(dzdTexel, vec2(0.0, 0.0) - f));
        bvec4 lit = lessThanEqual(zCorners, cornerDepths);

        if (all(lit)) {
            shadow = 1.0;
        } else if (!any(lit)) {
            shadow = shadowIntensity;
        } else {
            // Exact 8-pie-slice classification (Sen et al. 2003, Fig. 5C) fetching only pc + 1 active neighbor.
            vec2 pc = fetchSil(cell);
            vec2 v = f - pc;

            float cBL = cross2(vec2(0.0, 0.0) - pc, v);
            float cBR = cross2(vec2(1.0, 0.0) - pc, v);
            float cTR = cross2(vec2(1.0, 1.0) - pc, v);
            float cTL = cross2(vec2(0.0, 1.0) - pc, v);

            bool isLit = false;
            if (pc.y > 0.0 && cBL >= 0.0 && cBR <= 0.0) {
                vec2 pB = fetchSil(cell + ivec2(0, -1)) + vec2(0.0, -1.0);
                isLit = (cross2(pB - pc, v) >= 0.0) ? lit.z : lit.w;
            } else if (pc.x < 1.0 && cBR >= 0.0 && cTR <= 0.0) {
                vec2 pR = fetchSil(cell + ivec2(1, 0)) + vec2(1.0, 0.0);
                isLit = (cross2(pR - pc, v) >= 0.0) ? lit.y : lit.z;
            } else if (pc.y < 1.0 && cTR >= 0.0 && cTL <= 0.0) {
                vec2 pT = fetchSil(cell + ivec2(0, 1)) + vec2(0.0, 1.0);
                isLit = (cross2(pT - pc, v) >= 0.0) ? lit.x : lit.y;
            } else if (pc.x > 0.0) {
                vec2 pL = fetchSil(cell + ivec2(-1, 0)) + vec2(-1.0, 0.0);
                isLit = (cross2(pL - pc, v) >= 0.0) ? lit.w : lit.x;
            } else {
                // Degenerate corner fallback (f == pc at an exact texel corner).
                isLit = (f.y >= 0.5) ? ((f.x < 0.5) ? lit.x : lit.y) : ((f.x < 0.5) ? lit.w : lit.z);
            }

            shadow = isLit ? 1.0 : shadowIntensity;
        }
    }

    fragColor = shadePhong(vPosEye, N, L, shadow);
}
