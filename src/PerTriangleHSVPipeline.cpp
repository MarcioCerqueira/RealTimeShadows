#include "PerTriangleHSVPipeline.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include "AppUtils.h"
#include "CCShadowVolumesPipeline.h"

namespace {

constexpr GLenum kGlConservativeRasterizationNv = 0x9346;
constexpr std::uint32_t kBoundaryTri = 0xFFFFFFFFu;
constexpr int kMaxClusterDepth = 14;
constexpr size_t kMaxClusterTris = 64uz;
constexpr std::uint32_t kMaxL2Queue = 4u * 1024u * 1024u;    // 32 MiB of uvec2
constexpr std::uint32_t kMaxL1Queue = 16u * 1024u * 1024u;   // 128 MiB of uvec2
constexpr std::uint32_t kMaxLeafNodes = 16u * 1024u * 1024u; // 128 MiB of uvec2
constexpr std::uint32_t kEmptyHead = 0xFFFFFFFFu;
constexpr int kLightDepthSize = 2048;
constexpr int kLightHiZSize = 1024;
constexpr int kLightHiZMips = 11; // 1024 -> 1
constexpr int kRecvGridSize = 256;
constexpr int kRecvHiZMips = 9; // 256 -> 1

struct LightFrustumResult {
    glm::mat4 lightMVP{1.0f};
    glm::vec4 lightDepthRow{0.0f};
    float lightNear = 0.5f;
    float lightFar = 100.0f;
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

struct PTHSVParamsGpu {
    glm::vec4 rootMin{0.0f};
    glm::vec4 rootMax{0.0f};
    std::uint32_t hasVisibleSamples = 0u;
    std::uint32_t boundaryRecvOverflow = 0u;
    std::uint32_t l3ActiveMaskLo = 0u;
    std::uint32_t l3ActiveMaskHi = 0u;
    std::uint32_t activeClusterCount = 0u;
    std::uint32_t preparedCount = 0u;
    std::uint32_t l2QueueCount = 0u;
    std::uint32_t l1QueueCount = 0u;
    std::uint32_t leafNodeCount = 0u;
    std::uint32_t activeLeafTileCount = 0u;
    std::uint32_t pad0 = 0u;
    std::uint32_t pad1 = 0u;
    glm::uvec4 dispatchPrepare{0u};
    glm::uvec4 dispatchL3L2{0u};
    glm::uvec4 dispatchL1{0u};
    glm::uvec4 dispatchL0{0u};
    glm::uvec4 dispatchLeaf{0u};
};

static_assert(sizeof(PTHSVParamsGpu) == 160uz);

struct PTHSVClusterGpu {
    glm::vec4 minBounds{0.0f};
    glm::vec4 maxBounds{0.0f};
    std::uint32_t triBegin = 0u;
    std::uint32_t triCount = 0u;
    std::uint32_t pad0 = 0u;
    std::uint32_t pad1 = 0u;
};

static_assert(sizeof(PTHSVClusterGpu) == 48uz);

struct PreparedSVGpu {
    glm::vec4 p0{0.0f};
    glm::vec4 p1{0.0f};
    glm::vec4 p2{0.0f};
    glm::vec4 p3{0.0f};
    glm::vec4 p4{0.0f};
};

static_assert(sizeof(PreparedSVGpu) == 80uz);

struct HierNodeGpu {
    glm::vec4 minB{0.0f};
    glm::vec4 maxB{0.0f};
};

static_assert(sizeof(HierNodeGpu) == 32uz);

struct L0LeafGpu {
    glm::vec4 min0{0.0f};
    glm::vec4 max0{0.0f};
    glm::vec4 min1{0.0f};
    glm::vec4 max1{0.0f};
    glm::uvec4 masks{0u};
    glm::uvec2 litMask{0u};
    glm::uvec2 pad{0u};
};

static_assert(sizeof(L0LeafGpu) == 96uz);

struct TriBuildInfo {
    glm::uvec4 idx{0u}; // xyz = vertex indices, w = isClosedOutward
    glm::vec3 minB{0.0f};
    glm::vec3 maxB{0.0f};
    glm::vec3 centroid{0.0f};
    float areaSq = 0.0f;
};

struct ClusterWithArea {
    PTHSVClusterGpu gpu{};
    float totalAreaSq = 0.0f;
};

void deleteBuffer(GLuint &buf) noexcept {
    if (buf != 0u) {
        const GLuint released = std::exchange(buf, 0u);
        glDeleteBuffers(1, &released);
    }
}

void deleteTexture(GLuint &tex) noexcept {
    if (tex != 0u) {
        const GLuint released = std::exchange(tex, 0u);
        glDeleteTextures(1, &released);
    }
}

void deleteFramebuffer(GLuint &fbo) noexcept {
    if (fbo != 0u) {
        const GLuint released = std::exchange(fbo, 0u);
        glDeleteFramebuffers(1, &released);
    }
}

void setUintUniform(const ShaderProgram &shader, std::string_view name, std::uint32_t value) {
    if (const GLint loc = shader.uniformLocation(name); loc != -1) {
        glUniform1ui(loc, value);
    }
}

void setUvec2Uniform(const ShaderProgram &shader, std::string_view name, std::uint32_t x, std::uint32_t y) {
    if (const GLint loc = shader.uniformLocation(name); loc != -1) {
        glUniform2ui(loc, x, y);
    }
}

void setIvec2Uniform(const ShaderProgram &shader, std::string_view name, int x, int y) {
    if (const GLint loc = shader.uniformLocation(name); loc != -1) {
        glUniform2i(loc, x, y);
    }
}

} // namespace

void PerTriangleHSVPipeline::ensureInitialized(const Mesh &mesh) {
    if (initialized) {
        return;
    }

    hasNvConservativeRaster = (glewIsSupported("GL_NV_conservative_raster") == GL_TRUE);

    buildClustersShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/PTHSV/PTHSVBuildClusters.comp");
    buildHierarchyShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/PTHSV/PTHSVBuildHierarchy.comp");
    lightHiZShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/PTHSV/PTHSVLightHiZ.comp");
    recvHiZShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/PTHSV/PTHSVRecvHiZ.comp");
    cullClustersShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/PTHSV/PTHSVCullClusters.comp");
    prepareTrisShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/PTHSV/PTHSVPrepareTris.comp");
    setupDispatchShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/PTHSV/PTHSVSetupDispatch.comp");
    traverseL3L2Shader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/PTHSV/PTHSVTraverseL3L2.comp");
    traverseL1Shader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/PTHSV/PTHSVTraverseL1.comp");
    traverseL0Shader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/PTHSV/PTHSVTraverseL0.comp");
    evalLeavesShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/PTHSV/PTHSVEvalLeaves.comp");
    resolveShader = ShaderProgram::loadFullscreen("Shaders/ShadowVolumes/PTHSV/PTHSVResolve.frag");

    buildSceneBuffers(mesh);

    const PTHSVParamsGpu initParams{};
    glCreateBuffers(1, &paramsBuf);
    glNamedBufferStorage(paramsBuf, static_cast<GLsizeiptr>(sizeof(PTHSVParamsGpu)), &initParams,
                         GL_DYNAMIC_STORAGE_BIT);

    maxPreparedSVs = std::max<std::uint32_t>(65536u, std::min<std::uint32_t>(numTriangles, 524288u));
    glCreateBuffers(1, &preparedSVsBuf);
    glNamedBufferStorage(preparedSVsBuf,
                         static_cast<GLsizeiptr>(static_cast<size_t>(maxPreparedSVs) * sizeof(PreparedSVGpu)), nullptr,
                         0);

    glCreateBuffers(1, &l2WorkQueueBuf);
    glNamedBufferStorage(l2WorkQueueBuf, static_cast<GLsizeiptr>(static_cast<size_t>(kMaxL2Queue) * sizeof(glm::uvec2)),
                         nullptr, 0);

    glCreateBuffers(1, &l1WorkQueueBuf);
    glNamedBufferStorage(l1WorkQueueBuf, static_cast<GLsizeiptr>(static_cast<size_t>(kMaxL1Queue) * sizeof(glm::uvec2)),
                         nullptr, 0);

    glCreateBuffers(1, &leafNodesBuf);
    glNamedBufferStorage(leafNodesBuf, static_cast<GLsizeiptr>(static_cast<size_t>(kMaxLeafNodes) * sizeof(glm::uvec2)),
                         nullptr, 0);

    glCreateBuffers(1, &boundaryRecvBitsBuf);
    glNamedBufferStorage(boundaryRecvBitsBuf,
                         static_cast<GLsizeiptr>(static_cast<size_t>(kRecvGridSize) *
                                                 static_cast<size_t>(kRecvGridSize) * sizeof(std::uint32_t)),
                         nullptr, 0);

    glCreateTextures(GL_TEXTURE_2D, 1, &lightMaxDepthTex);
    glTextureStorage2D(lightMaxDepthTex, 1, GL_DEPTH_COMPONENT32F, kLightDepthSize, kLightDepthSize);
    glTextureParameteri(lightMaxDepthTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(lightMaxDepthTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(lightMaxDepthTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(lightMaxDepthTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glCreateFramebuffers(1, &lightDepthFbo);
    glNamedFramebufferTexture(lightDepthFbo, GL_DEPTH_ATTACHMENT, lightMaxDepthTex, 0);
    glNamedFramebufferDrawBuffer(lightDepthFbo, GL_NONE);
    glNamedFramebufferReadBuffer(lightDepthFbo, GL_NONE);
    if (const GLenum status = glCheckNamedFramebufferStatus(lightDepthFbo, GL_FRAMEBUFFER);
        status != GL_FRAMEBUFFER_COMPLETE) {
        throw std::runtime_error(std::format("PerTriangleHSV light max depth framebuffer incomplete (0x{:x})", status));
    }

    if (hasNvConservativeRaster) {
        glCreateTextures(GL_TEXTURE_2D, 1, &lightMinDepthTex);
        glTextureStorage2D(lightMinDepthTex, 1, GL_DEPTH_COMPONENT32F, kLightDepthSize, kLightDepthSize);
        glTextureParameteri(lightMinDepthTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTextureParameteri(lightMinDepthTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTextureParameteri(lightMinDepthTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTextureParameteri(lightMinDepthTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        glCreateFramebuffers(1, &lightMinDepthFbo);
        glNamedFramebufferTexture(lightMinDepthFbo, GL_DEPTH_ATTACHMENT, lightMinDepthTex, 0);
        glNamedFramebufferDrawBuffer(lightMinDepthFbo, GL_NONE);
        glNamedFramebufferReadBuffer(lightMinDepthFbo, GL_NONE);
        if (const GLenum status = glCheckNamedFramebufferStatus(lightMinDepthFbo, GL_FRAMEBUFFER);
            status != GL_FRAMEBUFFER_COMPLETE) {
            throw std::runtime_error(
                std::format("PerTriangleHSV light min depth framebuffer incomplete (0x{:x})", status));
        }
    }

    glCreateTextures(GL_TEXTURE_2D, 1, &lightHiZTex);
    glTextureStorage2D(lightHiZTex, kLightHiZMips, GL_R32F, kLightHiZSize, kLightHiZSize);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_BASE_LEVEL, 0);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_MAX_LEVEL, kLightHiZMips - 1);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(lightHiZTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glCreateTextures(GL_TEXTURE_2D, 1, &boundaryRecvHiZTex);
    glTextureStorage2D(boundaryRecvHiZTex, kRecvHiZMips, GL_R32F, kRecvGridSize, kRecvGridSize);
    glTextureParameteri(boundaryRecvHiZTex, GL_TEXTURE_BASE_LEVEL, 0);
    glTextureParameteri(boundaryRecvHiZTex, GL_TEXTURE_MAX_LEVEL, kRecvHiZMips - 1);
    glTextureParameteri(boundaryRecvHiZTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTextureParameteri(boundaryRecvHiZTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(boundaryRecvHiZTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(boundaryRecvHiZTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    initialized = true;
}

void PerTriangleHSVPipeline::buildSceneBuffers(const Mesh &mesh) {
    numTriangles = 0u;
    clusterCount = 0u;
    rayBias = 1e-4f;
    closedComponentBounds.clear();

    const auto &pts = mesh.getPointCloud();
    const size_t numVertices = pts.size() / 3uz;
    if (numVertices == 0uz) {
        return;
    }

    const WeldedAdjacencyData adj = buildWeldedAdjacency(mesh);
    if (adj.validTris.empty()) {
        return;
    }

    std::vector<glm::vec4> positions(numVertices);
    glm::vec3 sceneMin(pts[0], pts[1], pts[2]);
    glm::vec3 sceneMax = sceneMin;
    for (size_t i = 0uz; i < numVertices; i++) {
        const glm::vec3 p(pts[i * 3uz + 0uz], pts[i * 3uz + 1uz], pts[i * 3uz + 2uz]);
        positions[i] = glm::vec4(p, 1.0f);
        sceneMin = glm::min(sceneMin, p);
        sceneMax = glm::max(sceneMax, p);
    }

    const float sceneExtent = glm::length(sceneMax - sceneMin);
    rayBias = std::max(1e-4f, sceneExtent * 2e-5f);

    // Identify closed, outward-oriented manifold components for exact light back-face culling.
    const size_t numValidTris = adj.validTris.size();
    std::vector<std::uint8_t> visited(numValidTris, 0u);
    std::vector<std::uint8_t> isClosedOutward(numValidTris, 0u);
    std::vector<std::uint32_t> stack;
    std::vector<std::uint32_t> compTris;
    stack.reserve(256uz);
    compTris.reserve(256uz);

    auto loadPosD = [&pts](std::uint32_t idx) noexcept {
        const size_t base = static_cast<size_t>(idx) * 3uz;
        return glm::dvec3(pts[base + 0uz], pts[base + 1uz], pts[base + 2uz]);
    };

    for (size_t start = 0uz; start < numValidTris; start++) {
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
        glm::vec3 compMin(positions[adj.validTris[start][0]]);
        glm::vec3 compMax = compMin;

        while (!stack.empty()) {
            const std::uint32_t t = stack.back();
            stack.pop_back();
            compTris.push_back(t);

            if (t < adj.triHasNonManifoldEdge.size() && adj.triHasNonManifoldEdge[t] != 0u) {
                hasNonManifold = true;
            }

            const auto &tri = adj.validTris[t];
            const glm::dvec3 d0 = loadPosD(tri[0]);
            const glm::dvec3 d1 = loadPosD(tri[1]);
            const glm::dvec3 d2 = loadPosD(tri[2]);
            signedVol6 += glm::dot(d0, glm::cross(d1, d2));

            for (const std::uint32_t vIdx : tri) {
                const glm::vec3 p(positions[vIdx]);
                compMin = glm::min(compMin, p);
                compMax = glm::max(compMax, p);
            }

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
            closedComponentBounds.emplace_back(compMin, compMax);
            for (const std::uint32_t t : compTris) {
                isClosedOutward[t] = 1u;
            }
        }
    }

    // Build non-degenerate triangle array with bounds and closed-mesh flags.
    std::vector<TriBuildInfo> triInfos;
    triInfos.reserve(numValidTris);
    std::vector<std::uint32_t> triOrder;
    triOrder.reserve(numValidTris);

    for (size_t t = 0uz; t < numValidTris; t++) {
        const auto &tri = adj.validTris[t];
        const glm::vec3 p0(positions[tri[0]]);
        const glm::vec3 p1(positions[tri[1]]);
        const glm::vec3 p2(positions[tri[2]]);
        const glm::vec3 crossVec = glm::cross(p1 - p0, p2 - p0);
        const float areaSq = glm::dot(crossVec, crossVec);
        if (areaSq < 1e-20f) {
            continue;
        }
        const glm::vec3 minB = glm::min(glm::min(p0, p1), p2);
        const glm::vec3 maxB = glm::max(glm::max(p0, p1), p2);
        triOrder.push_back(static_cast<std::uint32_t>(triInfos.size()));
        triInfos.push_back(TriBuildInfo{
            .idx = glm::uvec4(tri[0], tri[1], tri[2], static_cast<std::uint32_t>(isClosedOutward[t])),
            .minB = minB,
            .maxB = maxB,
            .centroid = 0.5f * (minB + maxB),
            .areaSq = areaSq,
        });
    }

    if (triInfos.empty()) {
        return;
    }

    // Partition triangles into spatial BVH leaf clusters (<= 64 triangles each).
    std::vector<ClusterWithArea> rawClusters;
    const auto buildCluster = [&](const auto &self, size_t begin, size_t end, int depth) -> void {
        glm::vec3 minB = triInfos[triOrder[begin]].minB;
        glm::vec3 maxB = triInfos[triOrder[begin]].maxB;
        glm::vec3 cMin = triInfos[triOrder[begin]].centroid;
        glm::vec3 cMax = cMin;
        for (size_t i = begin + 1uz; i < end; i++) {
            const TriBuildInfo &ti = triInfos[triOrder[i]];
            minB = glm::min(minB, ti.minB);
            maxB = glm::max(maxB, ti.maxB);
            cMin = glm::min(cMin, ti.centroid);
            cMax = glm::max(cMax, ti.centroid);
        }

        const size_t count = end - begin;
        if (depth >= kMaxClusterDepth || count <= kMaxClusterTris) {
            for (size_t offset = 0uz; offset < count; offset += kMaxClusterTris) {
                const size_t chunk = std::min(kMaxClusterTris, count - offset);
                glm::vec3 chunkMin = triInfos[triOrder[begin + offset]].minB;
                glm::vec3 chunkMax = triInfos[triOrder[begin + offset]].maxB;
                float totalArea = 0.0f;
                for (size_t i = 0uz; i < chunk; i++) {
                    const TriBuildInfo &ti = triInfos[triOrder[begin + offset + i]];
                    chunkMin = glm::min(chunkMin, ti.minB);
                    chunkMax = glm::max(chunkMax, ti.maxB);
                    totalArea += ti.areaSq;
                }
                rawClusters.push_back(ClusterWithArea{
                    .gpu =
                        PTHSVClusterGpu{
                            .minBounds = glm::vec4(chunkMin, 0.0f),
                            .maxBounds = glm::vec4(chunkMax, 0.0f),
                            .triBegin = static_cast<std::uint32_t>(begin + offset),
                            .triCount = static_cast<std::uint32_t>(chunk),
                        },
                    .totalAreaSq = totalArea,
                });
            }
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
            triOrder.begin() + static_cast<std::ptrdiff_t>(end), [&triInfos, axis](std::uint32_t a, std::uint32_t b) {
                return triInfos[a].centroid[axis] < triInfos[b].centroid[axis];
            });

        self(self, begin, mid, depth + 1);
        self(self, mid, end, depth + 1);
    };
    buildCluster(buildCluster, 0uz, triOrder.size(), 0);

    // Order clusters by descending total area so large casters fill coarse full-shadow flags first.
    std::ranges::sort(rawClusters,
                      [](const ClusterWithArea &a, const ClusterWithArea &b) { return a.totalAreaSq > b.totalAreaSq; });

    std::vector<PTHSVClusterGpu> gpuClusters;
    gpuClusters.reserve(rawClusters.size());
    std::vector<glm::uvec4> packedIndices;
    packedIndices.reserve(triInfos.size());

    for (const ClusterWithArea &cl : rawClusters) {
        const auto newBegin = static_cast<std::uint32_t>(packedIndices.size());
        for (std::uint32_t i = 0u; i < cl.gpu.triCount; i++) {
            packedIndices.push_back(triInfos[triOrder[static_cast<size_t>(cl.gpu.triBegin) + i]].idx);
        }
        PTHSVClusterGpu g = cl.gpu;
        g.triBegin = newBegin;
        gpuClusters.push_back(g);
    }

    numTriangles = static_cast<std::uint32_t>(packedIndices.size());
    clusterCount = static_cast<std::uint32_t>(gpuClusters.size());

    glCreateBuffers(1, &scenePositionsBuf);
    const auto posBytes = std::as_bytes(std::span{positions});
    glNamedBufferStorage(scenePositionsBuf, static_cast<GLsizeiptr>(posBytes.size()), posBytes.data(), 0);

    glCreateBuffers(1, &sceneIndicesBuf);
    const auto idxBytes = std::as_bytes(std::span{packedIndices});
    glNamedBufferStorage(sceneIndicesBuf, static_cast<GLsizeiptr>(idxBytes.size()), idxBytes.data(), 0);

    glCreateBuffers(1, &clustersBuf);
    const auto clBytes = std::as_bytes(std::span{gpuClusters});
    glNamedBufferStorage(clustersBuf, static_cast<GLsizeiptr>(clBytes.size()), clBytes.data(), 0);

    glCreateBuffers(1, &activeClusterIdsBuf);
    glNamedBufferStorage(activeClusterIdsBuf,
                         static_cast<GLsizeiptr>(static_cast<size_t>(clusterCount) * sizeof(std::uint32_t)), nullptr,
                         0);
}

void PerTriangleHSVPipeline::ensureResolutionResources(int width, int height) {
    if (resWidth == width && resHeight == height && l0LeavesBuf != 0u) {
        return;
    }

    resWidth = width;
    resHeight = height;

    const auto uw = static_cast<std::uint32_t>(std::max(1, width));
    const auto uh = static_cast<std::uint32_t>(std::max(1, height));

    l0DimsX = (uw + 7u) / 8u;
    l0DimsY = (uh + 7u) / 8u;
    l1DimsX = (l0DimsX + 3u) / 4u;
    l1DimsY = (l0DimsY + 3u) / 4u;
    l2DimsX = (l1DimsX + 3u) / 4u;
    l2DimsY = (l1DimsY + 3u) / 4u;
    l3DimsX = (l2DimsX + 3u) / 4u;
    l3DimsY = (l2DimsY + 3u) / 4u;

    l0Count = l0DimsX * l0DimsY;
    l1Count = l1DimsX * l1DimsY;
    l2Count = l2DimsX * l2DimsY;
    l3Count = l3DimsX * l3DimsY;

    l1NodeOffset = 0u;
    l2NodeOffset = l1Count;
    l3NodeOffset = l1Count + l2Count;
    const std::uint32_t totalHierNodes = l1Count + l2Count + l3Count;

    l3FsOffset = 0u;
    l2FsOffset = l3Count;
    l1FsOffset = l3Count + l2Count;
    const std::uint32_t totalFsFlags = l3Count + l2Count + l1Count;

    deleteBuffer(l0LeavesBuf);
    deleteBuffer(hierNodesBuf);
    deleteBuffer(fullShadowFlagsBuf);
    deleteBuffer(tileListMetaBuf);

    glCreateBuffers(1, &l0LeavesBuf);
    glNamedBufferStorage(l0LeavesBuf, static_cast<GLsizeiptr>(static_cast<size_t>(l0Count) * sizeof(L0LeafGpu)),
                         nullptr, 0);

    glCreateBuffers(1, &hierNodesBuf);
    glNamedBufferStorage(
        hierNodesBuf, static_cast<GLsizeiptr>(static_cast<size_t>(totalHierNodes) * sizeof(HierNodeGpu)), nullptr, 0);

    glCreateBuffers(1, &fullShadowFlagsBuf);
    glNamedBufferStorage(fullShadowFlagsBuf,
                         static_cast<GLsizeiptr>(static_cast<size_t>(totalFsFlags) * sizeof(std::uint32_t)), nullptr,
                         0);

    glCreateBuffers(1, &tileListMetaBuf);
    glNamedBufferStorage(tileListMetaBuf,
                         static_cast<GLsizeiptr>(static_cast<size_t>(l0Count) * 2uz * sizeof(std::uint32_t)), nullptr,
                         0);
}

void PerTriangleHSVPipeline::render(AppContext &ctx) {
    ensureResolutionResources(ctx.windowWidth, ctx.windowHeight);

    const glm::vec3 lightWorld = ctx.computeLightPosition();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    const glm::mat4 mv = view * model;
    const glm::mat3 normalMatrix = glm::inverseTranspose(glm::mat3(mv));
    const glm::vec3 lightPosObj = glm::vec3(glm::inverse(model) * glm::vec4(lightWorld, 1.0f));
    const LightFrustumResult lightFrustum = computeTightLightFrustum(ctx, lightWorld, model);

    // Closed-mesh back-face culling is exact iff lightPosObj is strictly outside every closed component AABB.
    bool allowClosedBackfaceCull = !closedComponentBounds.empty();
    constexpr float kInsideMargin = 0.1f;
    for (const auto &[cMin, cMax] : closedComponentBounds) {
        if (lightPosObj.x >= cMin.x - kInsideMargin && lightPosObj.x <= cMax.x + kInsideMargin &&
            lightPosObj.y >= cMin.y - kInsideMargin && lightPosObj.y <= cMax.y + kInsideMargin &&
            lightPosObj.z >= cMin.z - kInsideMargin && lightPosObj.z <= cMax.z + kInsideMargin) {
            allowClosedBackfaceCull = false;
            break;
        }
    }

    // 1. Camera G-Buffer pass (object-space position, normal + gl_FrontFacing, albedo).
    ctx.renderGBuffer(lightWorld);

    beginShadowPrepGpuTiming();

    // 2a. Light-view max-depth pass (2048x2048 GL_DEPTH_COMPONENT32F) with conservative positive offset.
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

    // 2b. Optional conservative min-depth pass (positive offset + conservative raster prevents lit-floor
    // self-shadowing while capturing sub-texel wires, leaves, and slivers).
    if (hasNvConservativeRaster && lightMinDepthFbo != 0u) {
        glBindFramebuffer(GL_FRAMEBUFFER, lightMinDepthFbo);
        glViewport(0, 0, kLightDepthSize, kLightDepthSize);
        glPolygonOffset(1.5f, 4.0f);
        glEnable(GL_POLYGON_OFFSET_FILL);
        glEnable(kGlConservativeRasterizationNv);
        glClear(GL_DEPTH_BUFFER_BIT);

        ctx.commonDepthOnlyShader.use();
        ctx.commonDepthOnlyShader.setUniform("MVP", lightFrustum.lightMVP);
        ctx.sceneBuffers.drawGeometryOnly();

        glDisable(kGlConservativeRasterizationNv);
        glDisable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(0.0f, 0.0f);
    }

    // 2c. Build 11-mip R32F max-depth light Hi-Z pyramid (1024 -> 1) from 2048x2048 max-depth texture.
    lightHiZShader.use();
    lightHiZShader.setUniform("lightNear", lightFrustum.lightNear);
    lightHiZShader.setUniform("lightFar", lightFrustum.lightFar);
    glBindSampler(0, 0);

    lightHiZShader.setUniform("isBasePass", 1);
    lightHiZShader.setUniform("srcLevel", 0);
    setIvec2Uniform(lightHiZShader, "srcSize", kLightDepthSize, kLightDepthSize);
    setIvec2Uniform(lightHiZShader, "dstSize", kLightHiZSize, kLightHiZSize);
    glBindTextureUnit(0, lightMaxDepthTex);
    lightHiZShader.setUniform("maxDepthTex", 0);
    glBindImageTexture(0, lightHiZTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    glDispatchCompute((kLightHiZSize + 7) / 8, (kLightHiZSize + 7) / 8, 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

    lightHiZShader.setUniform("isBasePass", 0);
    glBindTextureUnit(0, lightHiZTex);
    lightHiZShader.setUniform("srcMipTex", 0);
    int srcDim = kLightHiZSize;
    for (int level = 1; level < kLightHiZMips; level++) {
        const int dstDim = std::max(1, srcDim / 2);
        lightHiZShader.setUniform("srcLevel", level - 1);
        setIvec2Uniform(lightHiZShader, "srcSize", srcDim, srcDim);
        setIvec2Uniform(lightHiZShader, "dstSize", dstDim, dstDim);
        glBindImageTexture(0, lightHiZTex, level, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
        glDispatchCompute((dstDim + 7) / 8, (dstDim + 7) / 8, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        srcDim = dstDim;
    }

    // 3. Reset per-frame counters, full-shadow flags, boundary-receiver grid, and leaf linked-list heads.
    constexpr std::uint32_t kZero = 0u;
    constexpr std::array<std::uint32_t, 12> kResetCounters{};
    glNamedBufferSubData(paramsBuf, 32, static_cast<GLsizeiptr>(sizeof(kResetCounters)), kResetCounters.data());
    glClearNamedBufferData(fullShadowFlagsBuf, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &kZero);
    glClearNamedBufferData(boundaryRecvBitsBuf, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &kZero);
    glClearNamedBufferSubData(tileListMetaBuf, GL_R32UI, 0,
                              static_cast<GLsizeiptr>(static_cast<size_t>(l0Count) * sizeof(std::uint32_t)),
                              GL_RED_INTEGER, GL_UNSIGNED_INT, &kEmptyHead);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

    // 4. Build L0 (8x8) view-sample clusters with per-pixel 4-tap slope classification & boundary splatting.
    buildClustersShader.use();
    buildClustersShader.bindTexture(8, "vertexMap", ctx.gBufferVertexTex.id());
    buildClustersShader.bindTexture(9, "normalMap", ctx.gBufferNormalTex.id());
    buildClustersShader.bindTexture(14, "lightMaxCompare", lightMaxDepthTex);
    buildClustersShader.bindTexture(15, "lightMinCompare",
                                    hasNvConservativeRaster ? lightMinDepthTex : lightMaxDepthTex);
    glBindSampler(8, 0);
    glBindSampler(9, 0);
    ctx.pcfSampler.bind(14u);
    ctx.pcfSampler.bind(15u);
    buildClustersShader.setUniform("lightTexelSize", 1.0f / static_cast<float>(kLightDepthSize));
    buildClustersShader.setUniform("MV", mv);
    buildClustersShader.setUniform("lightMVP", lightFrustum.lightMVP);
    buildClustersShader.setUniform("lightDepthRow", lightFrustum.lightDepthRow);
    buildClustersShader.setUniform("lightNear", lightFrustum.lightNear);
    buildClustersShader.setUniform("recvGridSize", kRecvGridSize);
    buildClustersShader.setUniform("lightPosObj", lightPosObj);
    buildClustersShader.setUniform("rayBias", rayBias);
    setIvec2Uniform(buildClustersShader, "screenSize", ctx.windowWidth, ctx.windowHeight);
    setUvec2Uniform(buildClustersShader, "l0Dims", l0DimsX, l0DimsY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, l0LeavesBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, boundaryRecvBitsBuf);
    glDispatchCompute(l0DimsX, l0DimsY, 1u);
    glBindSampler(14, 0);
    glBindSampler(15, 0);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // 5. Build bottom-up 4x4 AABB hierarchy over active boundary tiles only (L1, L2, L3, Root).
    buildHierarchyShader.use();
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, l0LeavesBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, hierNodesBuf);

    buildHierarchyShader.setUniform("level", 1);
    setUvec2Uniform(buildHierarchyShader, "childDims", l0DimsX, l0DimsY);
    setUvec2Uniform(buildHierarchyShader, "parentDims", l1DimsX, l1DimsY);
    setUintUniform(buildHierarchyShader, "childOffset", 0u);
    setUintUniform(buildHierarchyShader, "parentOffset", l1NodeOffset);
    setUintUniform(buildHierarchyShader, "l3Count", l3Count);
    glDispatchCompute((l1DimsX + 7u) / 8u, (l1DimsY + 7u) / 8u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    buildHierarchyShader.setUniform("level", 2);
    setUvec2Uniform(buildHierarchyShader, "childDims", l1DimsX, l1DimsY);
    setUvec2Uniform(buildHierarchyShader, "parentDims", l2DimsX, l2DimsY);
    setUintUniform(buildHierarchyShader, "childOffset", l1NodeOffset);
    setUintUniform(buildHierarchyShader, "parentOffset", l2NodeOffset);
    glDispatchCompute((l2DimsX + 7u) / 8u, (l2DimsY + 7u) / 8u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    buildHierarchyShader.setUniform("level", 3);
    setUvec2Uniform(buildHierarchyShader, "childDims", l2DimsX, l2DimsY);
    setUvec2Uniform(buildHierarchyShader, "parentDims", l3DimsX, l3DimsY);
    setUintUniform(buildHierarchyShader, "childOffset", l2NodeOffset);
    setUintUniform(buildHierarchyShader, "parentOffset", l3NodeOffset);
    glDispatchCompute((l3DimsX + 7u) / 8u, (l3DimsY + 7u) / 8u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    buildHierarchyShader.setUniform("level", 4);
    setUintUniform(buildHierarchyShader, "childOffset", l3NodeOffset);
    glDispatchCompute(1u, 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // 6. Build 9-mip 256x256 boundary-receiver max-Z Hi-Z pyramid.
    recvHiZShader.use();
    recvHiZShader.setUniform("gridSize", kRecvGridSize);
    recvHiZShader.setUniform("isBasePass", 1);
    recvHiZShader.setUniform("srcLevel", 0);
    setIvec2Uniform(recvHiZShader, "srcSize", kRecvGridSize, kRecvGridSize);
    setIvec2Uniform(recvHiZShader, "dstSize", kRecvGridSize, kRecvGridSize);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, boundaryRecvBitsBuf);
    glBindImageTexture(0, boundaryRecvHiZTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    glDispatchCompute((kRecvGridSize + 7) / 8, (kRecvGridSize + 7) / 8, 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

    recvHiZShader.setUniform("isBasePass", 0);
    glBindTextureUnit(0, boundaryRecvHiZTex);
    glBindSampler(0, 0);
    recvHiZShader.setUniform("srcMipTex", 0);
    int rSrcDim = kRecvGridSize;
    for (int level = 1; level < kRecvHiZMips; level++) {
        const int rDstDim = std::max(1, rSrcDim / 2);
        recvHiZShader.setUniform("srcLevel", level - 1);
        setIvec2Uniform(recvHiZShader, "srcSize", rSrcDim, rSrcDim);
        setIvec2Uniform(recvHiZShader, "dstSize", rDstDim, rDstDim);
        glBindImageTexture(0, boundaryRecvHiZTex, level, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
        glDispatchCompute((rDstDim + 7) / 8, (rDstDim + 7) / 8, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        rSrcDim = rDstDim;
    }

    // 7. Single-pass GPU-driven cluster culling, SV preparation, hierarchy traversal, and leaf evaluation.
    if (clusterCount > 0u) {
        glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, paramsBuf);

        // 7a. Cluster-level culling against lightHiZ and boundaryRecvHiZ.
        cullClustersShader.use();
        glBindTextureUnit(0, lightHiZTex);
        glBindTextureUnit(1, boundaryRecvHiZTex);
        glBindSampler(0, 0);
        glBindSampler(1, 0);
        cullClustersShader.setUniform("lightHiZ", 0);
        cullClustersShader.setUniform("boundaryRecvHiZ", 1);
        setUintUniform(cullClustersShader, "clusterCount", clusterCount);
        cullClustersShader.setUniform("lightMVP", lightFrustum.lightMVP);
        cullClustersShader.setUniform("lightDepthRow", lightFrustum.lightDepthRow);
        cullClustersShader.setUniform("lightNear", lightFrustum.lightNear);
        cullClustersShader.setUniform("lightHiZSize", kLightHiZSize);
        cullClustersShader.setUniform("lightHiZMaxMip", kLightHiZMips - 1);
        cullClustersShader.setUniform("recvHiZSize", kRecvGridSize);
        cullClustersShader.setUniform("recvHiZMaxMip", kRecvHiZMips - 1);
        cullClustersShader.setUniform("rayBias", rayBias);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, clustersBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, activeClusterIdsBuf);
        glDispatchCompute((clusterCount + 63u) / 64u, 1u, 1u);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 7b. Setup & dispatch PrepareTris (1 workgroup per surviving cluster).
        setupDispatchShader.use();
        setupDispatchShader.setUniform("stage", 0);
        setUintUniform(setupDispatchShader, "capacity", clusterCount);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
        glDispatchCompute(1u, 1u, 1u);
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

        prepareTrisShader.use();
        glBindTextureUnit(0, lightHiZTex);
        glBindTextureUnit(1, boundaryRecvHiZTex);
        glBindSampler(0, 0);
        glBindSampler(1, 0);
        prepareTrisShader.setUniform("lightHiZ", 0);
        prepareTrisShader.setUniform("boundaryRecvHiZ", 1);
        prepareTrisShader.setUniform("lightMVP", lightFrustum.lightMVP);
        prepareTrisShader.setUniform("lightDepthRow", lightFrustum.lightDepthRow);
        prepareTrisShader.setUniform("lightNear", lightFrustum.lightNear);
        prepareTrisShader.setUniform("lightHiZSize", kLightHiZSize);
        prepareTrisShader.setUniform("lightHiZMaxMip", kLightHiZMips - 1);
        prepareTrisShader.setUniform("recvHiZSize", kRecvGridSize);
        prepareTrisShader.setUniform("recvHiZMaxMip", kRecvHiZMips - 1);
        prepareTrisShader.setUniform("allowClosedBackfaceCull", allowClosedBackfaceCull ? 1 : 0);
        prepareTrisShader.setUniform("rayBias", rayBias);
        prepareTrisShader.setUniform("lightPosObj", lightPosObj);
        setUintUniform(prepareTrisShader, "clusterCount", clusterCount);
        setUintUniform(prepareTrisShader, "maxPreparedSVs", maxPreparedSVs);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, scenePositionsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sceneIndicesBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, preparedSVsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, clustersBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, activeClusterIdsBuf);
        glDispatchComputeIndirect(80);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 7c. Setup & dispatch L3 -> L2 traversal.
        setupDispatchShader.use();
        setupDispatchShader.setUniform("stage", 1);
        setUintUniform(setupDispatchShader, "capacity", maxPreparedSVs);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
        glDispatchCompute(1u, 1u, 1u);
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

        traverseL3L2Shader.use();
        setUvec2Uniform(traverseL3L2Shader, "l2Dims", l2DimsX, l2DimsY);
        setUvec2Uniform(traverseL3L2Shader, "l3Dims", l3DimsX, l3DimsY);
        setUintUniform(traverseL3L2Shader, "l2NodeOffset", l2NodeOffset);
        setUintUniform(traverseL3L2Shader, "l3NodeOffset", l3NodeOffset);
        setUintUniform(traverseL3L2Shader, "l3Count", l3Count);
        setUintUniform(traverseL3L2Shader, "l3FsOffset", l3FsOffset);
        setUintUniform(traverseL3L2Shader, "l2FsOffset", l2FsOffset);
        setUintUniform(traverseL3L2Shader, "maxPreparedSVs", maxPreparedSVs);
        setUintUniform(traverseL3L2Shader, "maxL2Queue", kMaxL2Queue);
        traverseL3L2Shader.setUniform("rayBias", rayBias);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, preparedSVsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, hierNodesBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, fullShadowFlagsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, l2WorkQueueBuf);
        glDispatchComputeIndirect(96);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 7d. Setup & dispatch L1 traversal.
        setupDispatchShader.use();
        setupDispatchShader.setUniform("stage", 2);
        setUintUniform(setupDispatchShader, "capacity", kMaxL2Queue);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
        glDispatchCompute(1u, 1u, 1u);
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

        traverseL1Shader.use();
        setUvec2Uniform(traverseL1Shader, "l1Dims", l1DimsX, l1DimsY);
        setUvec2Uniform(traverseL1Shader, "l2Dims", l2DimsX, l2DimsY);
        setUvec2Uniform(traverseL1Shader, "l3Dims", l3DimsX, l3DimsY);
        setUintUniform(traverseL1Shader, "l1NodeOffset", l1NodeOffset);
        setUintUniform(traverseL1Shader, "l2NodeOffset", l2NodeOffset);
        setUintUniform(traverseL1Shader, "l3FsOffset", l3FsOffset);
        setUintUniform(traverseL1Shader, "l2FsOffset", l2FsOffset);
        setUintUniform(traverseL1Shader, "l1FsOffset", l1FsOffset);
        setUintUniform(traverseL1Shader, "maxL2Queue", kMaxL2Queue);
        setUintUniform(traverseL1Shader, "maxL1Queue", kMaxL1Queue);
        traverseL1Shader.setUniform("rayBias", rayBias);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, preparedSVsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, hierNodesBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, fullShadowFlagsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, l2WorkQueueBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, l1WorkQueueBuf);
        glDispatchComputeIndirect(112);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 7e. Setup & dispatch L0 traversal.
        setupDispatchShader.use();
        setupDispatchShader.setUniform("stage", 3);
        setUintUniform(setupDispatchShader, "capacity", kMaxL1Queue);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
        glDispatchCompute(1u, 1u, 1u);
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

        traverseL0Shader.use();
        setUvec2Uniform(traverseL0Shader, "l0Dims", l0DimsX, l0DimsY);
        setUvec2Uniform(traverseL0Shader, "l1Dims", l1DimsX, l1DimsY);
        setUvec2Uniform(traverseL0Shader, "l2Dims", l2DimsX, l2DimsY);
        setUvec2Uniform(traverseL0Shader, "l3Dims", l3DimsX, l3DimsY);
        setUintUniform(traverseL0Shader, "l0Count", l0Count);
        setUintUniform(traverseL0Shader, "l1NodeOffset", l1NodeOffset);
        setUintUniform(traverseL0Shader, "l3FsOffset", l3FsOffset);
        setUintUniform(traverseL0Shader, "l2FsOffset", l2FsOffset);
        setUintUniform(traverseL0Shader, "l1FsOffset", l1FsOffset);
        setUintUniform(traverseL0Shader, "maxL1Queue", kMaxL1Queue);
        setUintUniform(traverseL0Shader, "maxLeafNodes", kMaxLeafNodes);
        traverseL0Shader.setUniform("rayBias", rayBias);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, preparedSVsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, l0LeavesBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, fullShadowFlagsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, l1WorkQueueBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, leafNodesBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, tileListMetaBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, hierNodesBuf);
        glDispatchComputeIndirect(128);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        // 7f. Setup & dispatch leaf per-pixel evaluation (exact Möller-Trumbore).
        setupDispatchShader.use();
        setupDispatchShader.setUniform("stage", 4);
        setUintUniform(setupDispatchShader, "capacity", l0Count);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, paramsBuf);
        glDispatchCompute(1u, 1u, 1u);
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

        evalLeavesShader.use();
        evalLeavesShader.bindTexture(8, "vertexMap", ctx.gBufferVertexTex.id());
        evalLeavesShader.bindTexture(9, "normalMap", ctx.gBufferNormalTex.id());
        glBindSampler(8, 0);
        glBindSampler(9, 0);
        evalLeavesShader.setUniform("lightPosObj", lightPosObj);
        evalLeavesShader.setUniform("rayBias", rayBias);
        setUvec2Uniform(evalLeavesShader, "l0Dims", l0DimsX, l0DimsY);
        setUvec2Uniform(evalLeavesShader, "l1Dims", l1DimsX, l1DimsY);
        setUvec2Uniform(evalLeavesShader, "l2Dims", l2DimsX, l2DimsY);
        setUvec2Uniform(evalLeavesShader, "l3Dims", l3DimsX, l3DimsY);
        setUintUniform(evalLeavesShader, "l0Count", l0Count);
        setUintUniform(evalLeavesShader, "l3FsOffset", l3FsOffset);
        setUintUniform(evalLeavesShader, "l2FsOffset", l2FsOffset);
        setUintUniform(evalLeavesShader, "l1FsOffset", l1FsOffset);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, preparedSVsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, l0LeavesBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, fullShadowFlagsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, leafNodesBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, tileListMetaBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, scenePositionsBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, sceneIndicesBuf);
        glDispatchComputeIndirect(144);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
    }

    endShadowPrepGpuTiming();

    // 8. Deferred Phong shading from L0Leaves + FullShadowFlags + G-Buffer.
    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);

    resolveShader.use();
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, l0LeavesBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, fullShadowFlagsBuf);
    ctx.configureGBufferUniforms(resolveShader);
    glBindSampler(8, 0);
    glBindSampler(9, 0);
    glBindSampler(10, 0);
    resolveShader.setUniform("MV", mv);
    resolveShader.setUniform("normalMatrix", normalMatrix);
    resolveShader.setUniform("lightPosition", worldToEyeLightPos(view, lightWorld));
    resolveShader.setUniform("shadowIntensity", ctx.shadowIntensity);
    resolveShader.setUniform("windowWidth", ctx.windowWidth);
    resolveShader.setUniform("windowHeight", ctx.windowHeight);
    setUvec2Uniform(resolveShader, "l0Dims", l0DimsX, l0DimsY);
    setUvec2Uniform(resolveShader, "l1Dims", l1DimsX, l1DimsY);
    setUvec2Uniform(resolveShader, "l2Dims", l2DimsX, l2DimsY);
    setUintUniform(resolveShader, "l3FsOffset", l3FsOffset);
    setUintUniform(resolveShader, "l2FsOffset", l2FsOffset);
    setUintUniform(resolveShader, "l1FsOffset", l1FsOffset);
    ctx.fullscreenQuad.draw();

    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    ShaderProgram::unbind();
}

void PerTriangleHSVPipeline::cleanup() noexcept {
    deleteBuffer(paramsBuf);
    deleteBuffer(scenePositionsBuf);
    deleteBuffer(sceneIndicesBuf);
    deleteBuffer(clustersBuf);
    deleteBuffer(activeClusterIdsBuf);
    deleteBuffer(preparedSVsBuf);
    deleteBuffer(l2WorkQueueBuf);
    deleteBuffer(l1WorkQueueBuf);
    deleteBuffer(leafNodesBuf);
    deleteBuffer(boundaryRecvBitsBuf);
    deleteBuffer(l0LeavesBuf);
    deleteBuffer(hierNodesBuf);
    deleteBuffer(fullShadowFlagsBuf);
    deleteBuffer(tileListMetaBuf);
    deleteFramebuffer(lightDepthFbo);
    deleteTexture(lightMaxDepthTex);
    deleteFramebuffer(lightMinDepthFbo);
    deleteTexture(lightMinDepthTex);
    deleteTexture(lightHiZTex);
    deleteTexture(boundaryRecvHiZTex);

    closedComponentBounds.clear();
    resWidth = 0;
    resHeight = 0;
    l0DimsX = 0u;
    l0DimsY = 0u;
    l1DimsX = 0u;
    l1DimsY = 0u;
    l2DimsX = 0u;
    l2DimsY = 0u;
    l3DimsX = 0u;
    l3DimsY = 0u;
    l0Count = 0u;
    l1Count = 0u;
    l2Count = 0u;
    l3Count = 0u;
    l1NodeOffset = 0u;
    l2NodeOffset = 0u;
    l3NodeOffset = 0u;
    l3FsOffset = 0u;
    l2FsOffset = 0u;
    l1FsOffset = 0u;
    numTriangles = 0u;
    clusterCount = 0u;
    maxPreparedSVs = 0u;
    hasNvConservativeRaster = false;

    if (std::exchange(initialized, false)) {
        buildClustersShader.reset();
        buildHierarchyShader.reset();
        lightHiZShader.reset();
        recvHiZShader.reset();
        cullClustersShader.reset();
        prepareTrisShader.reset();
        setupDispatchShader.reset();
        traverseL3L2Shader.reset();
        traverseL1Shader.reset();
        traverseL0Shader.reset();
        evalLeavesShader.reset();
        resolveShader.reset();
    }
}
