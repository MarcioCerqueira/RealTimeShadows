#include "ShadowVolumesRenderer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
#include "AppUtils.h"

namespace {

constexpr int kMaxBvhDepth = 8;
constexpr size_t kMinLeafTriangles = 64uz;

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
    std::uint32_t triEdgeIdx = 0;
    std::uint8_t reversed = 0;
};

struct TriBound {
    glm::vec3 minB{0.0f};
    glm::vec3 maxB{0.0f};
    glm::vec3 centroid{0.0f};
};

struct Plane {
    glm::vec3 normal{0.0f};
    float d = 0.0f;
};

[[nodiscard]] std::uint32_t canonicalFloatBits(float f) noexcept {
    return std::bit_cast<std::uint32_t>(f == 0.0f ? 0.0f : f);
}

[[nodiscard]] bool aabbsOverlap(const glm::vec3 &minA, const glm::vec3 &maxA, const glm::vec3 &minB,
                                const glm::vec3 &maxB) noexcept {
    return minA.x <= maxB.x && maxA.x >= minB.x && minA.y <= maxB.y && maxA.y >= minB.y && minA.z <= maxB.z &&
           maxA.z >= minB.z;
}

[[nodiscard]] bool isBoxStrictlyOutsidePlane(const glm::vec3 &minB, const glm::vec3 &maxB, const Plane &plane,
                                             float margin) noexcept {
    const glm::vec3 pMin(plane.normal.x >= 0.0f ? minB.x : maxB.x, plane.normal.y >= 0.0f ? minB.y : maxB.y,
                         plane.normal.z >= 0.0f ? minB.z : maxB.z);
    return glm::dot(plane.normal, pMin) + plane.d > margin;
}

} // namespace

void ShadowVolumesRenderer::selectTechnique(AppContext &ctx, TechniqueId technique) {
    ctx.resetAllShadowParams(technique);
    activeTechnique = technique;
}

void ShadowVolumesRenderer::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    phongShader =
        ShaderProgram::load("Shaders/ShadowVolumes/Stencil/Phong.vert", "Shaders/ShadowVolumes/Stencil/Phong.frag");
    extrudeZPassShader = ShaderProgram::load("Shaders/ShadowVolumes/Stencil/Extrude.vert",
                                             "Shaders/ShadowVolumes/Stencil/ExtrudeZPass.geom",
                                             "Shaders/ShadowVolumes/Stencil/Extrude.frag");
    extrudeZFailShader =
        ShaderProgram::load("Shaders/ShadowVolumes/Stencil/Extrude.vert", "Shaders/ShadowVolumes/Stencil/Extrude.geom",
                            "Shaders/ShadowVolumes/Stencil/Extrude.frag");
    buildAdjacencyAndBvh(*ctx.scene);
    initialized = true;
}

void ShadowVolumesRenderer::buildAdjacencyAndBvh(const Mesh &mesh) {
    bvhNodes.clear();
    bvhTris.clear();
    adjacencyIndexCount = 0;

    const auto &pts = mesh.getPointCloud();
    const auto &indices = mesh.getIndices();
    const size_t numVertices = pts.size() / 3uz;
    const size_t numTriangles = indices.size() / 3uz;
    if (numVertices == 0uz || numTriangles == 0uz) {
        return;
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

    // Filter degenerate triangles, build directed half-edges, and record per-triangle bounds for the shallow BVH.
    std::vector<std::array<std::uint32_t, 3>> validTris;
    std::vector<HalfEdge> halfEdges;
    std::vector<TriBound> triBounds;
    validTris.reserve(numTriangles);
    halfEdges.reserve(numTriangles * 3uz);
    triBounds.reserve(numTriangles);

    auto loadPos = [&pts](std::uint32_t idx) noexcept {
        const size_t base = static_cast<size_t>(idx) * 3uz;
        return glm::vec3(pts[base + 0uz], pts[base + 1uz], pts[base + 2uz]);
    };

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

        const auto validIdx = static_cast<std::uint32_t>(validTris.size());
        validTris.push_back({w0, w1, w2});

        const auto pushEdge = [&halfEdges, validIdx](std::uint32_t a, std::uint32_t b, std::uint32_t opp,
                                                     std::uint32_t localEdge) {
            halfEdges.push_back(HalfEdge{
                .lo = std::min(a, b),
                .hi = std::max(a, b),
                .opp = opp,
                .triEdgeIdx = validIdx * 3u + localEdge,
                .reversed = static_cast<std::uint8_t>(a > b ? 1u : 0u),
            });
        };
        pushEdge(w0, w1, w2, 0u);
        pushEdge(w1, w2, w0, 1u);
        pushEdge(w2, w0, w1, 2u);

        const glm::vec3 p0 = loadPos(w0);
        const glm::vec3 p1 = loadPos(w1);
        const glm::vec3 p2 = loadPos(w2);
        const glm::vec3 minB = glm::min(glm::min(p0, p1), p2);
        const glm::vec3 maxB = glm::max(glm::max(p0, p1), p2);
        triBounds.push_back(TriBound{
            .minB = minB,
            .maxB = maxB,
            .centroid = 0.5f * (minB + maxB),
        });
    }

    if (validTris.empty()) {
        return;
    }

    // 1-to-1 opposite-direction half-edge pairing (non-manifold extras safely stay as boundary sentinels).
    std::vector<std::uint32_t> adjOpp(validTris.size() * 3uz, 0u);
    for (size_t t = 0uz; t < validTris.size(); t++) {
        adjOpp[t * 3uz + 0uz] = validTris[t][0];
        adjOpp[t * 3uz + 1uz] = validTris[t][1];
        adjOpp[t * 3uz + 2uz] = validTris[t][2];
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

        const size_t pairCount = std::min(mid - start, end - mid);
        for (size_t k = 0uz; k < pairCount; k++) {
            const HalfEdge &fwd = halfEdges[start + k];
            const HalfEdge &rev = halfEdges[mid + k];
            adjOpp[fwd.triEdgeIdx] = rev.opp;
            adjOpp[rev.triEdgeIdx] = fwd.opp;
        }
        start = end;
    }

    std::vector<std::uint32_t> adjIndices;
    adjIndices.reserve(validTris.size() * 6uz);
    for (size_t t = 0uz; t < validTris.size(); t++) {
        const auto &tri = validTris[t];
        adjIndices.push_back(tri[0]);
        adjIndices.push_back(adjOpp[t * 3uz + 0uz]);
        adjIndices.push_back(tri[1]);
        adjIndices.push_back(adjOpp[t * 3uz + 1uz]);
        adjIndices.push_back(tri[2]);
        adjIndices.push_back(adjOpp[t * 3uz + 2uz]);
    }

    // Upload position-only vertex buffer and GL_TRIANGLES_ADJACENCY element buffer via OpenGL 4.5 DSA.
    if (adjacencyVao == 0) {
        glCreateVertexArrays(1, &adjacencyVao);
    }
    if (positionVbo == 0) {
        glCreateBuffers(1, &positionVbo);
    }
    if (adjacencyEbo == 0) {
        glCreateBuffers(1, &adjacencyEbo);
    }

    const auto posBytes = std::as_bytes(std::span{pts});
    glNamedBufferData(positionVbo, static_cast<GLsizeiptr>(posBytes.size()), posBytes.data(), GL_STATIC_DRAW);
    glVertexArrayVertexBuffer(adjacencyVao, 0u, positionVbo, 0, static_cast<GLsizei>(3 * sizeof(float)));
    glVertexArrayAttribFormat(adjacencyVao, 0u, 3, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(adjacencyVao, 0u, 0u);
    glEnableVertexArrayAttrib(adjacencyVao, 0u);

    const auto idxBytes = std::as_bytes(std::span{adjIndices});
    glNamedBufferData(adjacencyEbo, static_cast<GLsizeiptr>(idxBytes.size()), idxBytes.data(), GL_STATIC_DRAW);
    glVertexArrayElementBuffer(adjacencyVao, adjacencyEbo);
    adjacencyIndexCount = static_cast<GLsizei>(adjIndices.size());

    // Build shallow binary BVH (max depth 8, min leaf size 64 triangles) for conservative Z-Pass near-plane test.
    std::vector<std::uint32_t> triOrder(triBounds.size());
    for (size_t i = 0uz; i < triOrder.size(); i++) {
        triOrder[i] = static_cast<std::uint32_t>(i);
    }

    bvhNodes.reserve(512uz);
    const auto buildNode = [&](const auto &self, size_t begin, size_t end, int depth) -> int {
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

        const int nodeIdx = static_cast<int>(bvhNodes.size());
        bvhNodes.push_back(BvhNode{
            .minBounds = minB,
            .leftChild = -1,
            .maxBounds = maxB,
            .rightChild = -1,
        });

        const size_t count = end - begin;
        if (depth >= kMaxBvhDepth || count <= kMinLeafTriangles) {
            bvhNodes[static_cast<size_t>(nodeIdx)].triBegin = static_cast<std::uint32_t>(begin);
            bvhNodes[static_cast<size_t>(nodeIdx)].triEnd = static_cast<std::uint32_t>(end);
            return nodeIdx;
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

        const int left = self(self, begin, mid, depth + 1);
        const int right = self(self, mid, end, depth + 1);
        bvhNodes[static_cast<size_t>(nodeIdx)].leftChild = left;
        bvhNodes[static_cast<size_t>(nodeIdx)].rightChild = right;
        return nodeIdx;
    };
    buildNode(buildNode, 0uz, triOrder.size(), 0);
    bvhTris.resize(triOrder.size());
    for (size_t i = 0uz; i < triOrder.size(); i++) {
        bvhTris[i] = validTris[triOrder[i]];
    }
}

void ShadowVolumesRenderer::refitBvh(const Mesh &mesh) noexcept {
    if (bvhNodes.empty()) {
        return;
    }
    const auto &pts = mesh.getPointCloud();
    if (pts.empty()) {
        return;
    }

    auto loadPos = [&pts](std::uint32_t idx) noexcept {
        const size_t base = static_cast<size_t>(idx) * 3uz;
        return glm::vec3(pts[base + 0uz], pts[base + 1uz], pts[base + 2uz]);
    };

    // Nodes are stored in pre-order (parent index < child indices), so reverse iteration is bottom-up.
    for (size_t i = bvhNodes.size(); i > 0uz; i--) {
        BvhNode &node = bvhNodes[i - 1uz];
        if (node.leftChild < 0 && node.rightChild < 0) {
            if (node.triBegin >= node.triEnd || node.triEnd > bvhTris.size()) {
                continue;
            }
            const auto &firstTri = bvhTris[node.triBegin];
            glm::vec3 minB = loadPos(firstTri[0]);
            glm::vec3 maxB = minB;
            minB = glm::min(minB, loadPos(firstTri[1]));
            maxB = glm::max(maxB, loadPos(firstTri[1]));
            minB = glm::min(minB, loadPos(firstTri[2]));
            maxB = glm::max(maxB, loadPos(firstTri[2]));
            for (std::uint32_t t = node.triBegin + 1u; t < node.triEnd; t++) {
                const auto &tri = bvhTris[t];
                const glm::vec3 p0 = loadPos(tri[0]);
                const glm::vec3 p1 = loadPos(tri[1]);
                const glm::vec3 p2 = loadPos(tri[2]);
                minB = glm::min(minB, glm::min(glm::min(p0, p1), p2));
                maxB = glm::max(maxB, glm::max(glm::max(p0, p1), p2));
            }
            node.minBounds = minB;
            node.maxBounds = maxB;
        } else if (node.leftChild >= 0 && node.rightChild >= 0) {
            const BvhNode &left = bvhNodes[static_cast<size_t>(node.leftChild)];
            const BvhNode &right = bvhNodes[static_cast<size_t>(node.rightChild)];
            node.minBounds = glm::min(left.minBounds, right.minBounds);
            node.maxBounds = glm::max(left.maxBounds, right.maxBounds);
        } else if (node.leftChild >= 0) {
            const BvhNode &left = bvhNodes[static_cast<size_t>(node.leftChild)];
            node.minBounds = left.minBounds;
            node.maxBounds = left.maxBounds;
        } else {
            const BvhNode &right = bvhNodes[static_cast<size_t>(node.rightChild)];
            node.minBounds = right.minBounds;
            node.maxBounds = right.maxBounds;
        }
    }
}

void ShadowVolumesRenderer::ensureStencilTarget(int width, int height) {
    if (depthStencilTex != 0 && stencilFbo != 0 && stencilWidth == width && stencilHeight == height) {
        return;
    }

    if (stencilFbo != 0) {
        glDeleteFramebuffers(1, &stencilFbo);
        stencilFbo = 0;
    }
    if (depthStencilTex != 0) {
        glDeleteTextures(1, &depthStencilTex);
        depthStencilTex = 0;
    }
    if (depthViewTex != 0) {
        glDeleteTextures(1, &depthViewTex);
        depthViewTex = 0;
    }

    glCreateTextures(GL_TEXTURE_2D, 1, &depthStencilTex);
    glTextureStorage2D(depthStencilTex, 1, GL_DEPTH24_STENCIL8, width, height);
    glTextureParameteri(depthStencilTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(depthStencilTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(depthStencilTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(depthStencilTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTextureParameteri(depthStencilTex, GL_DEPTH_STENCIL_TEXTURE_MODE, GL_STENCIL_INDEX);

    glGenTextures(1, &depthViewTex);
    glTextureView(depthViewTex, GL_TEXTURE_2D, depthStencilTex, GL_DEPTH24_STENCIL8, 0, 1, 0, 1);
    glTextureParameteri(depthViewTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(depthViewTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(depthViewTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(depthViewTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTextureParameteri(depthViewTex, GL_DEPTH_STENCIL_TEXTURE_MODE, GL_DEPTH_COMPONENT);

    glCreateFramebuffers(1, &stencilFbo);
    glNamedFramebufferTexture(stencilFbo, GL_DEPTH_STENCIL_ATTACHMENT, depthStencilTex, 0);
    glNamedFramebufferDrawBuffer(stencilFbo, GL_NONE);
    glNamedFramebufferReadBuffer(stencilFbo, GL_NONE);

    const GLenum status = glCheckNamedFramebufferStatus(stencilFbo, GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        throw std::runtime_error(std::format("ShadowVolumes stencil framebuffer incomplete (status=0x{:x})", status));
    }

    stencilWidth = width;
    stencilHeight = height;
}

bool ShadowVolumesRenderer::isCameraNearPlaneOutsideShadowVolumes(const glm::mat4 &mvp,
                                                                  const glm::vec3 &lightObj) const noexcept {
    if (bvhNodes.empty()) {
        return true;
    }

    constexpr float kMargin = 0.05f;
    const glm::mat4 invMVP = glm::inverse(mvp);
    constexpr std::array<glm::vec3, 4> kNdcNearCorners{{
        {-1.0f, -1.0f, -1.0f},
        {1.0f, -1.0f, -1.0f},
        {1.0f, 1.0f, -1.0f},
        {-1.0f, 1.0f, -1.0f},
    }};

    std::array<glm::vec3, 4> c{};
    glm::vec3 pyrMin = lightObj;
    glm::vec3 pyrMax = lightObj;
    for (size_t i = 0uz; i < 4uz; i++) {
        const glm::vec4 clip = invMVP * glm::vec4(kNdcNearCorners[i], 1.0f);
        if (std::abs(clip.w) < 1e-8f) {
            return false;
        }
        c[i] = glm::vec3(clip) / clip.w;
        pyrMin = glm::min(pyrMin, c[i]);
        pyrMax = glm::max(pyrMax, c[i]);
    }
    pyrMin -= glm::vec3(kMargin);
    pyrMax += glm::vec3(kMargin);

    // Construct 6 outward-facing planes bounding the convex pyramid between lightObj and the camera near-plane quad.
    std::array<Plane, 6> planes{};
    glm::vec3 nBase = glm::cross(c[1] - c[0], c[2] - c[0]);
    const float nBaseLen = glm::length(nBase);
    if (nBaseLen < 1e-8f) {
        return false;
    }
    nBase /= nBaseLen;
    const float sideLight = glm::dot(nBase, lightObj - c[0]);
    if (std::abs(sideLight) <= kMargin) {
        return false;
    }
    if (sideLight > 0.0f) {
        nBase = -nBase;
    }
    planes[0] = Plane{.normal = nBase, .d = -glm::dot(nBase, c[0])};
    planes[1] = Plane{.normal = -nBase, .d = glm::dot(nBase, lightObj)};

    const glm::vec3 pyramidCenter = 0.5f * lightObj + 0.125f * (c[0] + c[1] + c[2] + c[3]);
    for (size_t i = 0uz; i < 4uz; i++) {
        const glm::vec3 &a = c[i];
        const glm::vec3 &b = c[(i + 1uz) % 4uz];
        glm::vec3 n = glm::cross(a - lightObj, b - lightObj);
        const float len = glm::length(n);
        if (len < 1e-8f) {
            return false;
        }
        n /= len;
        if (glm::dot(n, pyramidCenter - lightObj) > 0.0f) {
            n = -n;
        }
        planes[2uz + i] = Plane{.normal = n, .d = -glm::dot(n, lightObj)};
    }

    std::array<int, 32> stack{};
    int top = 0;
    stack[static_cast<size_t>(top++)] = 0;
    while (top > 0) {
        const BvhNode &node = bvhNodes[static_cast<size_t>(stack[static_cast<size_t>(--top)])];
        if (!aabbsOverlap(node.minBounds, node.maxBounds, pyrMin, pyrMax)) {
            continue;
        }

        bool disjoint = false;
        for (const Plane &plane : planes) {
            if (isBoxStrictlyOutsidePlane(node.minBounds, node.maxBounds, plane, kMargin)) {
                disjoint = true;
                break;
            }
        }
        if (disjoint) {
            continue;
        }

        if (node.leftChild < 0 && node.rightChild < 0) {
            return false;
        }
        if (node.leftChild >= 0 && top < static_cast<int>(stack.size())) {
            stack[static_cast<size_t>(top++)] = node.leftChild;
        }
        if (node.rightChild >= 0 && top < static_cast<int>(stack.size())) {
            stack[static_cast<size_t>(top++)] = node.rightChild;
        }
    }

    return true;
}

void ShadowVolumesRenderer::render(AppContext &ctx) {
    if (activeTechnique == TechniqueId::PerTriangleHSV) {
        pthsvPipeline.ensureInitialized(*ctx.scene);
        recordFramePreprocessMs(0.0);
        pthsvPipeline.render(ctx);
        return;
    }

    ensureInitialized(ctx);
    ensureStencilTarget(ctx.windowWidth, ctx.windowHeight);

    const bool useCC = (activeTechnique == TechniqueId::CCShadowVolumes);
    const bool useZPPlus = (activeTechnique == TechniqueId::ZPPlus);
    bool useZPass = false;
    if (useCC) {
        ccPipeline.ensureInitialized(*ctx.scene);
        recordFramePreprocessMs(0.0);
    } else if (useZPPlus) {
        zpPlusPipeline.ensureInitialized(*ctx.scene);
        recordFramePreprocessMs(0.0);
    } else {
        const auto preStart = std::chrono::steady_clock::now();
        refitBvh(*ctx.scene);
        const auto preEnd = std::chrono::steady_clock::now();
        recordFramePreprocessMs(std::chrono::duration<double, std::milli>(preEnd - preStart).count());
    }

    const glm::vec3 lightWorld = ctx.computeLightPosition();
    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    const glm::mat4 mvp = proj * view * model;
    const glm::vec3 lightObj = glm::vec3(glm::inverse(model) * glm::vec4(lightWorld, 1.0f));
    if (!useZPPlus) {
        useZPass = isCameraNearPlaneOutsideShadowVolumes(mvp, lightObj);
    }

    // Pass 1: Depth-only pre-pass into the offscreen depth+stencil target.
    glBindFramebuffer(GL_FRAMEBUFFER, stencilFbo);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_STENCIL_TEST);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glStencilMask(0xFF);
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    ctx.commonDepthOnlyShader.use();
    ctx.commonDepthOnlyShader.setUniform("MVP", mvp);
    ctx.sceneBuffers.drawGeometryOnly();

    // Pass 2: Shadow volume extrusion (CC, ZP+, or baseline geometry shader).
    if (useCC) {
        ccPipeline.renderShadowVolumes(ctx, stencilFbo, depthViewTex, lightWorld, view, model, mvp, lightObj, useZPass);
    } else if (useZPPlus) {
        zpPlusPipeline.renderShadowVolumes(ctx, stencilFbo, lightWorld, view, model, mvp, lightObj);
    } else if (adjacencyVao != 0 && adjacencyIndexCount > 0) {
        glEnable(GL_STENCIL_TEST);
        glDepthMask(GL_FALSE);
        glDepthFunc(GL_LESS);
        glStencilFunc(GL_ALWAYS, 0, 0xFF);

        if (useZPass) {
            glDisable(GL_DEPTH_CLAMP);
            glStencilOpSeparate(GL_FRONT, GL_KEEP, GL_KEEP, GL_INCR_WRAP);
            glStencilOpSeparate(GL_BACK, GL_KEEP, GL_KEEP, GL_DECR_WRAP);
            extrudeZPassShader.use();
            extrudeZPassShader.setUniform("MVP", mvp);
            extrudeZPassShader.setUniform("lightPosition", lightObj);
        } else {
            glEnable(GL_DEPTH_CLAMP);
            glStencilOpSeparate(GL_BACK, GL_KEEP, GL_INCR_WRAP, GL_KEEP);
            glStencilOpSeparate(GL_FRONT, GL_KEEP, GL_DECR_WRAP, GL_KEEP);
            extrudeZFailShader.use();
            extrudeZFailShader.setUniform("MVP", mvp);
            extrudeZFailShader.setUniform("lightPosition", lightObj);
        }

        glBindVertexArray(adjacencyVao);
        glDrawElements(GL_TRIANGLES_ADJACENCY, adjacencyIndexCount, GL_UNSIGNED_INT, nullptr);

        glDisable(GL_DEPTH_CLAMP);
        glDisable(GL_STENCIL_TEST);
    }

    // Pass 3: Single forward Phong pass sampling the stencil texture directly.
    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    phongShader.use();
    glDepthFunc(GL_LESS);
    ctx.configurePhongUniforms(phongShader, proj, view, model, lightWorld, true);
    phongShader.setUniform("shadowIntensity", ctx.shadowIntensity);
    phongShader.bindTexture(0, "stencilMap", depthStencilTex);
    glBindSampler(0, 0);
    ctx.sceneBuffers.draw(phongShader, *ctx.scene, ctx.sceneTextures);

    // Restore clean GL state for other pipelines.
    glDisable(GL_BLEND);
    glDisable(GL_STENCIL_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    ShaderProgram::unbind();
}

void ShadowVolumesRenderer::cleanup() {
    if (adjacencyVao != 0) {
        const GLuint released = std::exchange(adjacencyVao, 0u);
        glDeleteVertexArrays(1, &released);
    }
    if (positionVbo != 0) {
        const GLuint released = std::exchange(positionVbo, 0u);
        glDeleteBuffers(1, &released);
    }
    if (adjacencyEbo != 0) {
        const GLuint released = std::exchange(adjacencyEbo, 0u);
        glDeleteBuffers(1, &released);
    }
    if (stencilFbo != 0) {
        const GLuint released = std::exchange(stencilFbo, 0u);
        glDeleteFramebuffers(1, &released);
    }
    if (depthStencilTex != 0) {
        const GLuint released = std::exchange(depthStencilTex, 0u);
        glDeleteTextures(1, &released);
    }
    if (depthViewTex != 0) {
        const GLuint released = std::exchange(depthViewTex, 0u);
        glDeleteTextures(1, &released);
    }
    ccPipeline.cleanup();
    pthsvPipeline.cleanup();
    zpPlusPipeline.cleanup();
    adjacencyIndexCount = 0;
    stencilWidth = 0;
    stencilHeight = 0;
    bvhNodes.clear();
    bvhTris.clear();

    if (std::exchange(initialized, false)) {
        phongShader.reset();
        extrudeZPassShader.reset();
        extrudeZFailShader.reset();
    }
}
