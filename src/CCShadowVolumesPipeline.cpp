#include "CCShadowVolumesPipeline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
#include <glm/gtc/matrix_transform.hpp>
#include "AppUtils.h"

namespace {

constexpr std::uint32_t kBoundaryTri = 0xFFFFFFFFu;
constexpr int kMaxClusterDepth = 12;
constexpr size_t kMaxClusterTris = 128uz;
constexpr int kLightDepthSize = 512;
constexpr int kLightHiZMips = 10; // 512 -> 1
constexpr int kRecvGridSize = 128;
constexpr int kRecvHiZMips = 8; // 128 -> 1
constexpr int kNumSlices = 16;
constexpr int kSliceGridSize = 128;
constexpr int kSliceHiZMips = 8; // 128 -> 1
constexpr size_t kMinVertexCapacity = 65536uz;
constexpr size_t kMaxVertexCapacity = 20uz * 1024uz * 1024uz; // 320 MiB of vec4

struct PosKey {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::uint32_t z = 0;

    bool operator==(const PosKey &) const = default;
    auto operator<=>(const PosKey &) const = default;
};

struct VertexKeyEntry {
    PosKey key;
    std::uint32_t origIdx = 0;
};

struct HalfEdge {
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
    std::uint32_t opp = 0;
    std::uint32_t triIdx = 0;
    std::uint32_t triEdgeIdx = 0;
    std::uint8_t reversed = 0;
};

struct TriBound {
    glm::vec3 minB{0.0f};
    glm::vec3 maxB{0.0f};
    glm::vec3 centroid{0.0f};
};

[[nodiscard]] std::uint32_t canonicalFloatBits(float f) noexcept {
    return std::bit_cast<std::uint32_t>(f == 0.0f ? 0.0f : f);
}

void deleteBuffer(GLuint &buf) noexcept {
    if (buf != 0) {
        const GLuint released = std::exchange(buf, 0u);
        glDeleteBuffers(1, &released);
    }
}

void deleteTexture(GLuint &tex) noexcept {
    if (tex != 0) {
        const GLuint released = std::exchange(tex, 0u);
        glDeleteTextures(1, &released);
    }
}

void deleteFramebuffer(GLuint &fbo) noexcept {
    if (fbo != 0) {
        const GLuint released = std::exchange(fbo, 0u);
        glDeleteFramebuffers(1, &released);
    }
}

void deleteVao(GLuint &vao) noexcept {
    if (vao != 0) {
        const GLuint released = std::exchange(vao, 0u);
        glDeleteVertexArrays(1, &released);
    }
}

struct LightFrustumResult {
    glm::mat4 lightMVP{1.0f};
    glm::vec4 lightDepthRow{0.0f};
    float lightNear = 0.5f;
    float lightFar = 100.0f;
};

struct SlicePlanesResult {
    int mode = 0; // 0=continuous fallback, 1=Top, 2=Bottom, 3=Right, 4=Left
    std::array<glm::vec4, kNumSlices + 1> planes{};
};

[[nodiscard]] LightFrustumResult computeTightLightFrustum(const AppContext &ctx, const glm::vec3 &lightWorld,
                                                          const glm::mat4 &model) noexcept {
    const glm::mat4 lightView = glm::lookAt(lightWorld, ctx.lightAt, ctx.lightUp);
    const glm::mat4 lv = lightView * model;

    const glm::vec3 &bMin = ctx.sceneMinBounds;
    const glm::vec3 &bMax = ctx.sceneMaxBounds;
    const std::array<glm::vec3, 8> corners{{
        {bMin.x, bMin.y, bMin.z},
        {bMax.x, bMin.y, bMin.z},
        {bMin.x, bMax.y, bMin.z},
        {bMax.x, bMax.y, bMin.z},
        {bMin.x, bMin.y, bMax.z},
        {bMax.x, bMin.y, bMax.z},
        {bMin.x, bMax.y, bMax.z},
        {bMax.x, bMax.y, bMax.z},
    }};

    bool allInFront = true;
    float minEyeZ = 1e30f;
    float maxEyeZ = -1e30f;
    float minTanX = 1e30f;
    float maxTanX = -1e30f;
    float minTanY = 1e30f;
    float maxTanY = -1e30f;

    for (const glm::vec3 &c : corners) {
        const glm::vec3 p = glm::vec3(lv * glm::vec4(c, 1.0f));
        const float eyeZ = -p.z;
        minEyeZ = std::min(minEyeZ, eyeZ);
        maxEyeZ = std::max(maxEyeZ, eyeZ);
        if (eyeZ <= 0.5f) {
            allInFront = false;
        } else {
            const float tx = p.x / eyeZ;
            const float ty = p.y / eyeZ;
            minTanX = std::min(minTanX, tx);
            maxTanX = std::max(maxTanX, tx);
            minTanY = std::min(minTanY, ty);
            maxTanY = std::max(maxTanY, ty);
        }
    }

    LightFrustumResult out{};
    if (allInFront) {
        out.lightNear = std::max(0.5f, minEyeZ * 0.95f);
        out.lightFar = std::max(out.lightNear + 1.0f, maxEyeZ * 1.05f);

        constexpr float kMaxHalfTan = 2.0f;
        const float padX = std::max(0.05f, 0.05f * (maxTanX - minTanX));
        const float padY = std::max(0.05f, 0.05f * (maxTanY - minTanY));
        const float lx = std::clamp(minTanX - padX, -kMaxHalfTan, kMaxHalfTan);
        const float rx = std::clamp(maxTanX + padX, -kMaxHalfTan, kMaxHalfTan);
        const float by = std::clamp(minTanY - padY, -kMaxHalfTan, kMaxHalfTan);
        const float ty = std::clamp(maxTanY + padY, -kMaxHalfTan, kMaxHalfTan);

        if (rx > lx + 1e-3f && ty > by + 1e-3f) {
            const glm::mat4 lightProj = glm::frustum(lx * out.lightNear, rx * out.lightNear, by * out.lightNear,
                                                     ty * out.lightNear, out.lightNear, out.lightFar);
            out.lightMVP = lightProj * lv;
        } else {
            const glm::mat4 lightProj = glm::perspective(glm::radians(90.0f), 1.0f, out.lightNear, out.lightFar);
            out.lightMVP = lightProj * lv;
        }
    } else {
        out.lightNear = 0.5f;
        out.lightFar = std::max(100.0f, maxEyeZ * 1.05f);
        const glm::mat4 lightProj = glm::perspective(glm::radians(90.0f), 1.0f, out.lightNear, out.lightFar);
        out.lightMVP = lightProj * lv;
    }

    out.lightDepthRow = glm::vec4(-lv[0][2], -lv[1][2], -lv[2][2], -lv[3][2]);
    return out;
}

[[nodiscard]] SlicePlanesResult computeSlicePlanes(const AppContext &ctx, const glm::vec3 &lightWorld,
                                                   const glm::mat4 &view, const glm::mat4 &model,
                                                   const glm::vec3 &lightObj, bool useZPass) noexcept {
    SlicePlanesResult out{};
    if (!useZPass || ctx.windowHeight <= 0) {
        return out;
    }

    const glm::vec3 lightCam = glm::vec3(view * glm::vec4(lightWorld, 1.0f));
    const float aspect = static_cast<float>(ctx.windowWidth) / static_cast<float>(ctx.windowHeight);
    const float tanY = std::tan(glm::radians(ctx.fov * 0.5f));
    const float tanX = tanY * aspect;
    const float absZ = std::abs(lightCam.z);

    const std::array<float, 4> margins{{
        lightCam.y - tanY * absZ,  // 1: Top
        -lightCam.y - tanY * absZ, // 2: Bottom
        lightCam.x - tanX * absZ,  // 3: Right
        -lightCam.x - tanX * absZ, // 4: Left
    }};

    int bestMode = 0;
    float bestMargin = 1e-3f;
    for (int i = 0; i < 4; i++) {
        if (margins[static_cast<size_t>(i)] > bestMargin) {
            bestMargin = margins[static_cast<size_t>(i)];
            bestMode = i + 1;
        }
    }
    if (bestMode == 0) {
        return out;
    }

    const glm::mat4 mvT = glm::transpose(view * model);
    const glm::vec4 lightObjH(lightObj, 1.0f);
    for (int k = 0; k <= kNumSlices; k++) {
        const float frac = static_cast<float>(k) / static_cast<float>(kNumSlices);
        glm::vec3 nCam(0.0f);
        switch (bestMode) {
        case 1: {
            const float yk = 1.0f - 2.0f * frac;
            nCam = glm::normalize(glm::vec3(0.0f, 1.0f, yk * tanY));
            break;
        }
        case 2: {
            const float yk = -1.0f + 2.0f * frac;
            nCam = glm::normalize(glm::vec3(0.0f, -1.0f, -yk * tanY));
            break;
        }
        case 3: {
            const float xk = 1.0f - 2.0f * frac;
            nCam = glm::normalize(glm::vec3(1.0f, 0.0f, xk * tanX));
            break;
        }
        default: {
            const float xk = -1.0f + 2.0f * frac;
            nCam = glm::normalize(glm::vec3(-1.0f, 0.0f, -xk * tanX));
            break;
        }
        }

        glm::vec4 pl = mvT * glm::vec4(nCam, 0.0f);
        const float len = glm::length(glm::vec3(pl));
        if (len <= 1e-6f) {
            return SlicePlanesResult{};
        }
        pl /= len;
        if (glm::dot(pl, lightObjH) <= 1e-4f) {
            return SlicePlanesResult{};
        }
        out.planes[static_cast<size_t>(k)] = pl;
    }

    out.mode = bestMode;
    return out;
}

[[nodiscard]] std::vector<std::uint8_t> classifyClosedOutwardTriangles(const WeldedAdjacencyData &adj,
                                                                       const std::vector<float> &pts) {
    const size_t numTris = adj.validTris.size();
    std::vector<std::uint8_t> visited(numTris, 0u);
    std::vector<std::uint8_t> isClosedOutward(numTris, 0u);
    std::vector<std::uint32_t> stack;
    std::vector<std::uint32_t> compTris;
    stack.reserve(256uz);
    compTris.reserve(256uz);

    auto loadPosD = [&pts](std::uint32_t idx) noexcept {
        const size_t base = static_cast<size_t>(idx) * 3uz;
        return glm::dvec3(pts[base + 0uz], pts[base + 1uz], pts[base + 2uz]);
    };

    for (size_t start = 0uz; start < numTris; start++) {
        if (visited[start] != 0u) {
            continue;
        }
        visited[start] = 1u;
        stack.clear();
        compTris.clear();
        stack.push_back(static_cast<std::uint32_t>(start));

        bool hasBoundary = false;
        bool hasNonManifold = false;
        double signedVol6 = 0.0;
        while (!stack.empty()) {
            const std::uint32_t t = stack.back();
            stack.pop_back();
            compTris.push_back(t);

            if (t < adj.triHasNonManifoldEdge.size() && adj.triHasNonManifoldEdge[t] != 0u) {
                hasNonManifold = true;
            }

            const auto &tri = adj.validTris[t];
            const glm::dvec3 p0 = loadPosD(tri[0]);
            const glm::dvec3 p1 = loadPosD(tri[1]);
            const glm::dvec3 p2 = loadPosD(tri[2]);
            signedVol6 += glm::dot(p0, glm::cross(p1, p2));

            for (size_t e = 0uz; e < 3uz; e++) {
                const std::uint32_t nb = adj.adjTri[static_cast<size_t>(t) * 3uz + e];
                if (nb == kBoundaryTri) {
                    hasBoundary = true;
                } else if (visited[nb] == 0u) {
                    visited[nb] = 1u;
                    stack.push_back(nb);
                }
            }
        }

        if (!hasBoundary && !hasNonManifold && signedVol6 > 0.0) {
            for (const std::uint32_t t : compTris) {
                isClosedOutward[t] = 1u;
            }
        }
    }

    return isClosedOutward;
}

} // namespace

WeldedAdjacencyData buildWeldedAdjacency(const Mesh &mesh) {
    WeldedAdjacencyData out;

    const auto &pts = mesh.getPointCloud();
    const auto &indices = mesh.getIndices();
    const size_t numVertices = pts.size() / 3uz;
    const size_t numTriangles = indices.size() / 3uz;
    if (numVertices == 0uz || numTriangles == 0uz) {
        return out;
    }

    // Weld vertices sharing identical object-space positions so UV/normal seams do not create fake silhouette edges.
    std::vector<VertexKeyEntry> sortedVerts;
    sortedVerts.reserve(numVertices);
    for (size_t i = 0uz; i < numVertices; i++) {
        sortedVerts.push_back(VertexKeyEntry{
            .key = PosKey{.x = canonicalFloatBits(pts[i * 3uz + 0uz]),
                          .y = canonicalFloatBits(pts[i * 3uz + 1uz]),
                          .z = canonicalFloatBits(pts[i * 3uz + 2uz])},
            .origIdx = static_cast<std::uint32_t>(i),
        });
    }
    std::ranges::sort(sortedVerts, [](const VertexKeyEntry &a, const VertexKeyEntry &b) {
        if (a.key != b.key) {
            return a.key < b.key;
        }
        return a.origIdx < b.origIdx;
    });

    std::vector<std::uint32_t> weldId(numVertices, 0u);
    std::uint32_t canonicalIdx = sortedVerts[0].origIdx;
    weldId[canonicalIdx] = canonicalIdx;
    for (size_t i = 1uz; i < sortedVerts.size(); i++) {
        if (sortedVerts[i].key != sortedVerts[i - 1uz].key) {
            canonicalIdx = sortedVerts[i].origIdx;
        }
        weldId[sortedVerts[i].origIdx] = canonicalIdx;
    }

    std::vector<HalfEdge> halfEdges;
    out.validTris.reserve(numTriangles);
    halfEdges.reserve(numTriangles * 3uz);

    for (size_t t = 0uz; t < numTriangles; t++) {
        const int i0 = indices[t * 3uz + 0uz];
        const int i1 = indices[t * 3uz + 1uz];
        const int i2 = indices[t * 3uz + 2uz];
        if (i0 < 0 || i1 < 0 || i2 < 0 || std::cmp_greater_equal(i0, numVertices) ||
            std::cmp_greater_equal(i1, numVertices) || std::cmp_greater_equal(i2, numVertices)) {
            continue;
        }

        const std::uint32_t w0 = weldId[static_cast<size_t>(i0)];
        const std::uint32_t w1 = weldId[static_cast<size_t>(i1)];
        const std::uint32_t w2 = weldId[static_cast<size_t>(i2)];
        if (w0 == w1 || w1 == w2 || w2 == w0) {
            continue;
        }

        const auto validIdx = static_cast<std::uint32_t>(out.validTris.size());
        out.validTris.push_back({w0, w1, w2});

        const auto pushEdge = [&halfEdges, validIdx](std::uint32_t a, std::uint32_t b, std::uint32_t opp,
                                                     std::uint32_t localEdge) {
            halfEdges.push_back(HalfEdge{
                .lo = std::min(a, b),
                .hi = std::max(a, b),
                .opp = opp,
                .triIdx = validIdx,
                .triEdgeIdx = validIdx * 3u + localEdge,
                .reversed = static_cast<std::uint8_t>(a > b ? 1u : 0u),
            });
        };
        pushEdge(w0, w1, w2, 0u);
        pushEdge(w1, w2, w0, 1u);
        pushEdge(w2, w0, w1, 2u);
    }

    if (out.validTris.empty()) {
        return out;
    }

    // 1-to-1 opposite-direction half-edge pairing (non-manifold extras safely stay as boundary sentinels).
    out.adjOpp.resize(out.validTris.size() * 3uz);
    out.adjTri.assign(out.validTris.size() * 3uz, kBoundaryTri);
    out.triHasNonManifoldEdge.assign(out.validTris.size(), 0u);
    for (size_t t = 0uz; t < out.validTris.size(); t++) {
        out.adjOpp[t * 3uz + 0uz] = out.validTris[t][0];
        out.adjOpp[t * 3uz + 1uz] = out.validTris[t][1];
        out.adjOpp[t * 3uz + 2uz] = out.validTris[t][2];
    }

    std::ranges::sort(halfEdges, [](const HalfEdge &a, const HalfEdge &b) {
        if (a.lo != b.lo) {
            return a.lo < b.lo;
        }
        if (a.hi != b.hi) {
            return a.hi < b.hi;
        }
        return a.reversed < b.reversed;
    });

    for (size_t start = 0uz; start < halfEdges.size();) {
        const std::uint32_t lo = halfEdges[start].lo;
        const std::uint32_t hi = halfEdges[start].hi;
        size_t end = start;
        size_t mid = start;
        while (end < halfEdges.size() && halfEdges[end].lo == lo && halfEdges[end].hi == hi) {
            if (halfEdges[end].reversed == 0u) {
                mid = end + 1uz;
            }
            end++;
        }

        if (end - start != 2uz) {
            for (size_t k = start; k < end; k++) {
                out.triHasNonManifoldEdge[halfEdges[k].triIdx] = 1u;
            }
        }

        const size_t pairCount = std::min(mid - start, end - mid);
        for (size_t k = 0uz; k < pairCount; k++) {
            const HalfEdge &fwd = halfEdges[start + k];
            const HalfEdge &rev = halfEdges[mid + k];
            out.adjOpp[fwd.triEdgeIdx] = rev.opp;
            out.adjOpp[rev.triEdgeIdx] = fwd.opp;
            out.adjTri[fwd.triEdgeIdx] = rev.triIdx;
            out.adjTri[rev.triEdgeIdx] = fwd.triIdx;
        }
        start = end;
    }

    return out;
}

void CCShadowVolumesPipeline::ensureInitialized(const Mesh &mesh) {
    if (initialized) {
        return;
    }

    lightHiZShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/CC/CCLightHiZ.comp");
    receiverBoundsShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/CC/CCReceiverBounds.comp");
    receiverHiZShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/CC/CCReceiverHiZ.comp");
    sliceHiZShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/CC/CCSliceHiZ.comp");
    cullClampShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/CC/CCClusterCullClamp.comp");
    extrudeShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/CC/CCExtrude.comp");
    drawShader =
        ShaderProgram::load("Shaders/ShadowVolumes/CC/CCVolumeDraw.vert", "Shaders/ShadowVolumes/Stencil/Extrude.frag");

    buildClustersAndBuffers(mesh);
    createTargets();
    initialized = true;
}

void CCShadowVolumesPipeline::buildClustersAndBuffers(const Mesh &mesh) {
    clusterCount = 0;
    maxVertexCapacity = 0;

    const auto &pts = mesh.getPointCloud();
    const size_t numVertices = pts.size() / 3uz;
    if (numVertices == 0uz) {
        return;
    }

    const WeldedAdjacencyData adj = buildWeldedAdjacency(mesh);
    if (adj.validTris.empty()) {
        return;
    }

    const std::vector<std::uint8_t> closedOutwardTris = classifyClosedOutwardTriangles(adj, pts);

    auto loadPos = [&pts](std::uint32_t idx) noexcept {
        const size_t base = static_cast<size_t>(idx) * 3uz;
        return glm::vec3(pts[base + 0uz], pts[base + 1uz], pts[base + 2uz]);
    };

    std::vector<TriBound> triBounds;
    triBounds.reserve(adj.validTris.size());
    std::vector<std::uint32_t> triOrder(adj.validTris.size());
    for (size_t t = 0uz; t < adj.validTris.size(); t++) {
        const glm::vec3 p0 = loadPos(adj.validTris[t][0]);
        const glm::vec3 p1 = loadPos(adj.validTris[t][1]);
        const glm::vec3 p2 = loadPos(adj.validTris[t][2]);
        const glm::vec3 minB = glm::min(glm::min(p0, p1), p2);
        const glm::vec3 maxB = glm::max(glm::max(p0, p1), p2);
        triBounds.push_back(TriBound{.minB = minB, .maxB = maxB, .centroid = 0.5f * (minB + maxB)});
        triOrder[t] = static_cast<std::uint32_t>(t);
    }

    // Partition valid triangles into spatial k-D / BVH leaf clusters (<= 128 tris each).
    std::vector<GpuCluster> clusters;
    const auto buildCluster = [&](const auto &self, size_t begin, size_t end, int depth) -> void {
        glm::vec3 minB = triBounds[triOrder[begin]].minB;
        glm::vec3 maxB = triBounds[triOrder[begin]].maxB;
        glm::vec3 cMin = triBounds[triOrder[begin]].centroid;
        glm::vec3 cMax = cMin;
        for (size_t i = begin + 1uz; i < end; i++) {
            const TriBound &tb = triBounds[triOrder[i]];
            minB = glm::min(minB, tb.minB);
            maxB = glm::max(maxB, tb.maxB);
            cMin = glm::min(cMin, tb.centroid);
            cMax = glm::max(cMax, tb.centroid);
        }

        const size_t count = end - begin;
        if (depth >= kMaxClusterDepth || count <= kMaxClusterTris) {
            clusters.push_back(GpuCluster{
                .minBounds = glm::vec4(minB, 0.0f),
                .maxBounds = glm::vec4(maxB, 0.0f),
                .triBegin = static_cast<std::uint32_t>(begin),
                .triCount = static_cast<std::uint32_t>(count),
            });
            return;
        }

        const glm::vec3 extent = cMax - cMin;
        int axis = 0;
        if (extent.y > extent.x && extent.y >= extent.z) {
            axis = 1;
        } else if (extent.z > extent.x && extent.z > extent.y) {
            axis = 2;
        }

        const size_t mid = begin + count / 2uz;
        std::nth_element(
            triOrder.begin() + static_cast<std::ptrdiff_t>(begin), triOrder.begin() + static_cast<std::ptrdiff_t>(mid),
            triOrder.begin() + static_cast<std::ptrdiff_t>(end), [&triBounds, axis](std::uint32_t a, std::uint32_t b) {
                return triBounds[a].centroid[axis] < triBounds[b].centroid[axis];
            });

        self(self, begin, mid, depth + 1);
        self(self, mid, end, depth + 1);
    };
    buildCluster(buildCluster, 0uz, triOrder.size(), 0);

    // Ensure every cluster fits within the 128-thread compute workgroup.
    std::vector<GpuCluster> workgroupClusters;
    workgroupClusters.reserve(clusters.size());
    std::vector<std::uint32_t> remappedTriToCluster(adj.validTris.size(), 0u);
    for (const GpuCluster &cl : clusters) {
        if (cl.triCount <= static_cast<std::uint32_t>(kMaxClusterTris)) {
            const auto newId = static_cast<std::uint32_t>(workgroupClusters.size());
            workgroupClusters.push_back(cl);
            for (std::uint32_t i = 0u; i < cl.triCount; i++) {
                remappedTriToCluster[triOrder[cl.triBegin + i]] = newId;
            }
        } else {
            for (std::uint32_t offset = 0u; offset < cl.triCount;
                 offset += static_cast<std::uint32_t>(kMaxClusterTris)) {
                const std::uint32_t chunk = std::min(static_cast<std::uint32_t>(kMaxClusterTris), cl.triCount - offset);
                const std::uint32_t triBegin = cl.triBegin + offset;
                glm::vec3 minB = triBounds[triOrder[triBegin]].minB;
                glm::vec3 maxB = triBounds[triOrder[triBegin]].maxB;
                const auto newId = static_cast<std::uint32_t>(workgroupClusters.size());
                for (std::uint32_t i = 0u; i < chunk; i++) {
                    const std::uint32_t origIdx = triOrder[triBegin + i];
                    minB = glm::min(minB, triBounds[origIdx].minB);
                    maxB = glm::max(maxB, triBounds[origIdx].maxB);
                    remappedTriToCluster[origIdx] = newId;
                }
                workgroupClusters.push_back(GpuCluster{
                    .minBounds = glm::vec4(minB, 0.0f),
                    .maxBounds = glm::vec4(maxB, 0.0f),
                    .triBegin = triBegin,
                    .triCount = chunk,
                });
            }
        }
    }

    // Build vec4 vertex positions and leaf-ordered triangle adjacency buffer with neighbor cluster IDs.
    std::vector<glm::vec4> posVec4(numVertices);
    for (size_t i = 0uz; i < numVertices; i++) {
        posVec4[i] = glm::vec4(pts[i * 3uz + 0uz], pts[i * 3uz + 1uz], pts[i * 3uz + 2uz], 1.0f);
    }

    std::vector<GpuClusterTri> gpuTris(triOrder.size());
    for (size_t i = 0uz; i < triOrder.size(); i++) {
        const std::uint32_t origTri = triOrder[i];
        const auto &tri = adj.validTris[origTri];
        const std::uint32_t selfCluster = remappedTriToCluster[origTri];
        const auto neighborCluster = [&](std::uint32_t edgeOffset) noexcept {
            const std::uint32_t nbTri = adj.adjTri[static_cast<size_t>(origTri) * 3uz + edgeOffset];
            return (nbTri != kBoundaryTri) ? remappedTriToCluster[nbTri] : selfCluster;
        };

        gpuTris[i] = GpuClusterTri{
            .vAndOpp0 = {tri[0], tri[1], tri[2], adj.adjOpp[static_cast<size_t>(origTri) * 3uz + 0uz]},
            .oppAndAdj = {adj.adjOpp[static_cast<size_t>(origTri) * 3uz + 1uz],
                          adj.adjOpp[static_cast<size_t>(origTri) * 3uz + 2uz], neighborCluster(0u),
                          neighborCluster(1u)},
            .adj2AndPad = {neighborCluster(2u), static_cast<std::uint32_t>(closedOutwardTris[origTri]), 0u, 0u},
        };
    }

    clusterCount = static_cast<std::uint32_t>(workgroupClusters.size());
    const size_t capacity = std::clamp(adj.validTris.size() * 16uz, kMinVertexCapacity, kMaxVertexCapacity);
    maxVertexCapacity = static_cast<std::uint32_t>(capacity);

    glCreateBuffers(1, &vertexPosBuffer);
    const auto posBytes = std::as_bytes(std::span{posVec4});
    glNamedBufferStorage(vertexPosBuffer, static_cast<GLsizeiptr>(posBytes.size()), posBytes.data(), 0);

    glCreateBuffers(1, &clusterTrisBuffer);
    const auto triBytes = std::as_bytes(std::span{gpuTris});
    glNamedBufferStorage(clusterTrisBuffer, static_cast<GLsizeiptr>(triBytes.size()), triBytes.data(), 0);

    glCreateBuffers(1, &clustersBuffer);
    const auto clBytes = std::as_bytes(std::span{workgroupClusters});
    glNamedBufferStorage(clustersBuffer, static_cast<GLsizeiptr>(clBytes.size()), clBytes.data(), 0);

    glCreateBuffers(1, &clusterStatesBuffer);
    glNamedBufferStorage(clusterStatesBuffer, static_cast<GLsizeiptr>(workgroupClusters.size() * 16uz), nullptr, 0);

    glCreateBuffers(1, &activeClusterIdsBuffer);
    glNamedBufferStorage(activeClusterIdsBuffer,
                         static_cast<GLsizeiptr>(workgroupClusters.size() * sizeof(std::uint32_t)), nullptr, 0);

    glCreateBuffers(1, &extrudeDispatchBuffer);
    constexpr std::array<std::uint32_t, 3> kInitDispatch{0u, 1u, 1u};
    glNamedBufferStorage(extrudeDispatchBuffer, static_cast<GLsizeiptr>(sizeof(kInitDispatch)), kInitDispatch.data(),
                         GL_DYNAMIC_STORAGE_BIT);

    glCreateBuffers(1, &drawCmdBuffer);
    constexpr std::array<std::uint32_t, 4> kInitDraw{0u, 1u, 0u, 0u};
    glNamedBufferStorage(drawCmdBuffer, static_cast<GLsizeiptr>(sizeof(kInitDraw)), kInitDraw.data(),
                         GL_DYNAMIC_STORAGE_BIT);

    glCreateBuffers(1, &outVerticesBuffer);
    glNamedBufferStorage(outVerticesBuffer, static_cast<GLsizeiptr>(capacity * sizeof(glm::vec4)), nullptr, 0);

    glCreateBuffers(1, &recvMaxZBitsBuffer);
    glNamedBufferStorage(recvMaxZBitsBuffer,
                         static_cast<GLsizeiptr>(static_cast<size_t>(kRecvGridSize) *
                                                 static_cast<size_t>(kRecvGridSize) * sizeof(std::uint32_t)),
                         nullptr, 0);

    glCreateBuffers(1, &sliceMaxZBitsBuffer);
    glNamedBufferStorage(sliceMaxZBitsBuffer,
                         static_cast<GLsizeiptr>(static_cast<size_t>(kNumSlices) * static_cast<size_t>(kSliceGridSize) *
                                                 static_cast<size_t>(kSliceGridSize) * sizeof(std::uint32_t)),
                         nullptr, 0);

    glCreateVertexArrays(1, &emptyVao);
}

void CCShadowVolumesPipeline::createTargets() {
    glCreateTextures(GL_TEXTURE_2D, 1, &lightDepthTex);
    glTextureStorage2D(lightDepthTex, 1, GL_DEPTH_COMPONENT32F, kLightDepthSize, kLightDepthSize);
    glTextureParameteri(lightDepthTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(lightDepthTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(lightDepthTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(lightDepthTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glCreateFramebuffers(1, &lightDepthFbo);
    glNamedFramebufferTexture(lightDepthFbo, GL_DEPTH_ATTACHMENT, lightDepthTex, 0);
    glNamedFramebufferDrawBuffer(lightDepthFbo, GL_NONE);
    glNamedFramebufferReadBuffer(lightDepthFbo, GL_NONE);
    if (const GLenum status = glCheckNamedFramebufferStatus(lightDepthFbo, GL_FRAMEBUFFER);
        status != GL_FRAMEBUFFER_COMPLETE) {
        throw std::runtime_error(std::format("CCShadowVolumes light depth framebuffer incomplete (0x{:x})", status));
    }

    glCreateTextures(GL_TEXTURE_2D, 1, &lightHiZTex);
    glTextureStorage2D(lightHiZTex, kLightHiZMips, GL_R32F, kLightDepthSize, kLightDepthSize);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_BASE_LEVEL, 0);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_MAX_LEVEL, kLightHiZMips - 1);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glCreateTextures(GL_TEXTURE_2D, 1, &receiverHiZTex);
    glTextureStorage2D(receiverHiZTex, kRecvHiZMips, GL_R32F, kRecvGridSize, kRecvGridSize);
    glTextureParameteri(receiverHiZTex, GL_TEXTURE_BASE_LEVEL, 0);
    glTextureParameteri(receiverHiZTex, GL_TEXTURE_MAX_LEVEL, kRecvHiZMips - 1);
    glTextureParameteri(receiverHiZTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTextureParameteri(receiverHiZTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(receiverHiZTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(receiverHiZTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &sliceHiZTex);
    glTextureStorage3D(sliceHiZTex, kSliceHiZMips, GL_R32F, kSliceGridSize, kSliceGridSize, kNumSlices);
    glTextureParameteri(sliceHiZTex, GL_TEXTURE_BASE_LEVEL, 0);
    glTextureParameteri(sliceHiZTex, GL_TEXTURE_MAX_LEVEL, kSliceHiZMips - 1);
    glTextureParameteri(sliceHiZTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTextureParameteri(sliceHiZTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(sliceHiZTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(sliceHiZTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

void CCShadowVolumesPipeline::renderShadowVolumes(AppContext &ctx, GLuint stencilFbo, GLuint cameraDepthViewTex,
                                                  const glm::vec3 &lightWorld, const glm::mat4 &view,
                                                  const glm::mat4 &model, const glm::mat4 &mvp,
                                                  const glm::vec3 &lightObj, bool useZPass) {
    if (clusterCount == 0u || maxVertexCapacity == 0u) {
        return;
    }

    const LightFrustumResult lightFrustum = computeTightLightFrustum(ctx, lightWorld, model);
    const SlicePlanesResult slicePlanes = computeSlicePlanes(ctx, lightWorld, view, model, lightObj, useZPass);
    const bool useDiscrete = (slicePlanes.mode != 0);

    beginShadowPrepGpuTiming();

    // Pass 2a: Light-view depth pass into 512x512 GL_DEPTH_COMPONENT32F with positive polygon offset
    // so Hi-Z occlusion culling remains conservative.
    glBindFramebuffer(GL_FRAMEBUFFER, lightDepthFbo);
    glViewport(0, 0, kLightDepthSize, kLightDepthSize);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_STENCIL_TEST);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glPolygonOffset(2.0f, 4.0f);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glClear(GL_DEPTH_BUFFER_BIT);

    ctx.commonDepthOnlyShader.use();
    ctx.commonDepthOnlyShader.setUniform("MVP", lightFrustum.lightMVP);
    ctx.sceneBuffers.drawGeometryOnly();

    glDisable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(0.0f, 0.0f);

    // Pass 2b: Build max-depth light Hi-Z pyramid.
    lightHiZShader.use();
    lightHiZShader.setUniform("lightNear", lightFrustum.lightNear);
    lightHiZShader.setUniform("lightFar", lightFrustum.lightFar);
    glBindSampler(0, 0);

    lightHiZShader.setUniform("isBasePass", 1);
    lightHiZShader.setUniform("srcLevel", 0);
    glUniform2i(lightHiZShader.uniformLocation("srcSize"), kLightDepthSize, kLightDepthSize);
    glUniform2i(lightHiZShader.uniformLocation("dstSize"), kLightDepthSize, kLightDepthSize);
    glBindTextureUnit(0, lightDepthTex);
    lightHiZShader.setUniform("srcTex", 0);
    glBindImageTexture(0, lightHiZTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    glDispatchCompute((kLightDepthSize + 7) / 8, (kLightDepthSize + 7) / 8, 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

    lightHiZShader.setUniform("isBasePass", 0);
    glBindTextureUnit(0, lightHiZTex);
    int srcDim = kLightDepthSize;
    for (int level = 1; level < kLightHiZMips; level++) {
        const int dstDim = std::max(1, srcDim / 2);
        lightHiZShader.setUniform("srcLevel", level - 1);
        glUniform2i(lightHiZShader.uniformLocation("srcSize"), srcDim, srcDim);
        glUniform2i(lightHiZShader.uniformLocation("dstSize"), dstDim, dstDim);
        glBindImageTexture(0, lightHiZTex, level, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
        glDispatchCompute((dstDim + 7) / 8, (dstDim + 7) / 8, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        srcDim = dstDim;
    }

    // Pass 2c: Project visible camera depth pixels into either the 16-slice receiver Hi-Z array
    // (discrete capless clamping) or the 128x128 receiver max-Z grid (continuous fallback).
    const std::uint32_t zero = 0u;
    if (useDiscrete) {
        glClearNamedBufferData(sliceMaxZBitsBuffer, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);
    } else {
        glClearNamedBufferData(recvMaxZBitsBuffer, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);
    }

    receiverBoundsShader.use();
    receiverBoundsShader.setUniform("invCameraMVP", glm::inverse(mvp));
    receiverBoundsShader.setUniform("lightMVP", lightFrustum.lightMVP);
    receiverBoundsShader.setUniform("lightDepthRow", lightFrustum.lightDepthRow);
    glUniform2i(receiverBoundsShader.uniformLocation("screenSize"), ctx.windowWidth, ctx.windowHeight);
    receiverBoundsShader.setUniform("gridSize", kRecvGridSize);
    receiverBoundsShader.setUniform("sliceMode", slicePlanes.mode);
    receiverBoundsShader.setUniform("sliceGridSize", kSliceGridSize);
    glBindTextureUnit(0, cameraDepthViewTex);
    glBindSampler(0, 0);
    receiverBoundsShader.setUniform("cameraDepthTex", 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, recvMaxZBitsBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sliceMaxZBitsBuffer);
    glDispatchCompute((ctx.windowWidth + 63) / 64, (ctx.windowHeight + 63) / 64, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    if (useDiscrete) {
        sliceHiZShader.use();
        sliceHiZShader.setUniform("gridSize", kSliceGridSize);
        sliceHiZShader.setUniform("isBasePass", 1);
        sliceHiZShader.setUniform("srcLevel", 0);
        glUniform2i(sliceHiZShader.uniformLocation("srcSize"), kSliceGridSize, kSliceGridSize);
        glUniform2i(sliceHiZShader.uniformLocation("dstSize"), kSliceGridSize, kSliceGridSize);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sliceMaxZBitsBuffer);
        glBindImageTexture(0, sliceHiZTex, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_R32F);
        glDispatchCompute((kSliceGridSize + 7) / 8, (kSliceGridSize + 7) / 8, kNumSlices);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

        sliceHiZShader.setUniform("isBasePass", 0);
        glBindTextureUnit(0, sliceHiZTex);
        glBindSampler(0, 0);
        sliceHiZShader.setUniform("srcMipTex", 0);
        int sSrcDim = kSliceGridSize;
        for (int level = 1; level < kSliceHiZMips; level++) {
            const int sDstDim = std::max(1, sSrcDim / 2);
            sliceHiZShader.setUniform("srcLevel", level - 1);
            glUniform2i(sliceHiZShader.uniformLocation("srcSize"), sSrcDim, sSrcDim);
            glUniform2i(sliceHiZShader.uniformLocation("dstSize"), sDstDim, sDstDim);
            glBindImageTexture(0, sliceHiZTex, level, GL_TRUE, 0, GL_WRITE_ONLY, GL_R32F);
            glDispatchCompute((sDstDim + 7) / 8, (sDstDim + 7) / 8, kNumSlices);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            sSrcDim = sDstDim;
        }
    } else {
        receiverHiZShader.use();
        receiverHiZShader.setUniform("gridSize", kRecvGridSize);
        receiverHiZShader.setUniform("isBasePass", 1);
        receiverHiZShader.setUniform("srcLevel", 0);
        glUniform2i(receiverHiZShader.uniformLocation("srcSize"), kRecvGridSize, kRecvGridSize);
        glUniform2i(receiverHiZShader.uniformLocation("dstSize"), kRecvGridSize, kRecvGridSize);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, recvMaxZBitsBuffer);
        glBindImageTexture(0, receiverHiZTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
        glDispatchCompute((kRecvGridSize + 7) / 8, (kRecvGridSize + 7) / 8, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

        receiverHiZShader.setUniform("isBasePass", 0);
        glBindTextureUnit(0, receiverHiZTex);
        glBindSampler(0, 0);
        receiverHiZShader.setUniform("srcMipTex", 0);
        int rSrcDim = kRecvGridSize;
        for (int level = 1; level < kRecvHiZMips; level++) {
            const int rDstDim = std::max(1, rSrcDim / 2);
            receiverHiZShader.setUniform("srcLevel", level - 1);
            glUniform2i(receiverHiZShader.uniformLocation("srcSize"), rSrcDim, rSrcDim);
            glUniform2i(receiverHiZShader.uniformLocation("dstSize"), rDstDim, rDstDim);
            glBindImageTexture(0, receiverHiZTex, level, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
            glDispatchCompute((rDstDim + 7) / 8, (rDstDim + 7) / 8, 1);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            rSrcDim = rDstDim;
        }
    }

    // Pass 2d: GPU cluster culling & clamping (discrete slices or continuous fallback).
    constexpr std::array<std::uint32_t, 3> kResetDispatch{0u, 1u, 1u};
    glNamedBufferSubData(extrudeDispatchBuffer, 0, static_cast<GLsizeiptr>(sizeof(kResetDispatch)),
                         kResetDispatch.data());
    constexpr std::array<std::uint32_t, 4> kResetDraw{0u, 1u, 0u, 0u};
    glNamedBufferSubData(drawCmdBuffer, 0, static_cast<GLsizeiptr>(sizeof(kResetDraw)), kResetDraw.data());

    cullClampShader.use();
    glUniform1ui(cullClampShader.uniformLocation("clusterCount"), clusterCount);
    cullClampShader.setUniform("lightMVP", lightFrustum.lightMVP);
    cullClampShader.setUniform("lightDepthRow", lightFrustum.lightDepthRow);
    cullClampShader.setUniform("lightNear", lightFrustum.lightNear);
    cullClampShader.setUniform("lightFar", lightFrustum.lightFar);
    cullClampShader.setUniform("lightHiZSize", kLightDepthSize);
    cullClampShader.setUniform("lightHiZMaxMip", kLightHiZMips - 1);
    cullClampShader.setUniform("recvHiZSize", kRecvGridSize);
    cullClampShader.setUniform("recvHiZMaxMip", kRecvHiZMips - 1);
    cullClampShader.setUniform("useDiscreteSlices", useDiscrete ? 1 : 0);
    cullClampShader.setUniform("sliceHiZSize", kSliceGridSize);
    cullClampShader.setUniform("sliceHiZMaxMip", kSliceHiZMips - 1);
    cullClampShader.setUniform("lightPosition", lightObj);
    if (useDiscrete) {
        cullClampShader.setUniformArray("slicePlanes", std::span{slicePlanes.planes});
    }
    glBindTextureUnit(0, lightHiZTex);
    glBindSampler(0, 0);
    cullClampShader.setUniform("lightHiZ", 0);
    glBindTextureUnit(1, receiverHiZTex);
    glBindSampler(1, 0);
    cullClampShader.setUniform("receiverHiZ", 1);
    glBindTextureUnit(2, sliceHiZTex);
    glBindSampler(2, 0);
    cullClampShader.setUniform("sliceHiZ", 2);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, clustersBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, clusterStatesBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, activeClusterIdsBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, extrudeDispatchBuffer);
    glDispatchCompute((clusterCount + 63u) / 64u, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);

    // Pass 2e: Compute-shader extrusion for surviving clusters only.
    extrudeShader.use();
    extrudeShader.setUniform("MVP", mvp);
    extrudeShader.setUniform("lightPosition", lightObj);
    extrudeShader.setUniform("lightDepthRow", lightFrustum.lightDepthRow);
    extrudeShader.setUniform("useZPass", useZPass ? 1 : 0);
    extrudeShader.setUniform("useDiscreteSlices", useDiscrete ? 1 : 0);
    if (useDiscrete) {
        extrudeShader.setUniformArray("slicePlanes", std::span{slicePlanes.planes});
    }
    glUniform1ui(extrudeShader.uniformLocation("maxVertexCapacity"), maxVertexCapacity);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, vertexPosBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, clusterTrisBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, clustersBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, clusterStatesBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, activeClusterIdsBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, drawCmdBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, outVerticesBuffer);
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, extrudeDispatchBuffer);
    glDispatchComputeIndirect(0);
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);

    endShadowPrepGpuTiming();

    // Pass 3: Indirect stencil shadow volume pass.
    glBindFramebuffer(GL_FRAMEBUFFER, stencilFbo);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glEnable(GL_STENCIL_TEST);
    glDisable(GL_CULL_FACE);
    glDepthMask(GL_FALSE);
    glDepthFunc(GL_LESS);
    glStencilFunc(GL_ALWAYS, 0, 0xFF);

    if (useZPass) {
        glDisable(GL_DEPTH_CLAMP);
        glStencilOpSeparate(GL_FRONT, GL_KEEP, GL_KEEP, GL_INCR_WRAP);
        glStencilOpSeparate(GL_BACK, GL_KEEP, GL_KEEP, GL_DECR_WRAP);
    } else {
        glEnable(GL_DEPTH_CLAMP);
        glStencilOpSeparate(GL_BACK, GL_KEEP, GL_INCR_WRAP, GL_KEEP);
        glStencilOpSeparate(GL_FRONT, GL_KEEP, GL_DECR_WRAP, GL_KEEP);
    }

    drawShader.use();
    glUniform1ui(drawShader.uniformLocation("maxVertexCapacity"), maxVertexCapacity);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, outVerticesBuffer);
    glBindVertexArray(emptyVao);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, drawCmdBuffer);
    glDrawArraysIndirect(GL_TRIANGLES, nullptr);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
    glBindVertexArray(0);

    glDisable(GL_DEPTH_CLAMP);
    glDisable(GL_STENCIL_TEST);
}

void CCShadowVolumesPipeline::cleanup() {
    deleteBuffer(vertexPosBuffer);
    deleteBuffer(clusterTrisBuffer);
    deleteBuffer(clustersBuffer);
    deleteBuffer(clusterStatesBuffer);
    deleteBuffer(activeClusterIdsBuffer);
    deleteBuffer(extrudeDispatchBuffer);
    deleteBuffer(drawCmdBuffer);
    deleteBuffer(outVerticesBuffer);
    deleteBuffer(recvMaxZBitsBuffer);
    deleteBuffer(sliceMaxZBitsBuffer);
    deleteVao(emptyVao);

    deleteFramebuffer(lightDepthFbo);
    deleteTexture(lightDepthTex);
    deleteTexture(lightHiZTex);
    deleteTexture(receiverHiZTex);
    deleteTexture(sliceHiZTex);

    clusterCount = 0;
    maxVertexCapacity = 0;

    if (std::exchange(initialized, false)) {
        lightHiZShader.reset();
        receiverBoundsShader.reset();
        receiverHiZShader.reset();
        sliceHiZShader.reset();
        cullClampShader.reset();
        extrudeShader.reset();
        drawShader.reset();
    }
}
