#include "ZPPlusPipeline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>
#include <glm/gtc/matrix_transform.hpp>
#include "AppUtils.h"
#include "CCShadowVolumesPipeline.h"

namespace {

constexpr std::uint32_t kBoundaryTri = 0xFFFFFFFFu;
constexpr int kMaxClusterDepth = 12;
constexpr size_t kMaxClusterTris = 128uz;
constexpr size_t kMinVertexCapacity = 65536uz;
constexpr size_t kMaxVertexCapacity = 20uz * 1024uz * 1024uz; // 320 MiB of vec4
constexpr float kMinLightToNearPlaneDist = 0.25f;
constexpr float kPyramidPlaneMargin = 0.05f;

struct TriBound {
    glm::vec3 minB{0.0f};
    glm::vec3 maxB{0.0f};
    glm::vec3 centroid{0.0f};
};

struct Plane {
    glm::vec3 normal{0.0f};
    float d = 0.0f;
};

void deleteBuffer(GLuint &buf) noexcept {
    if (buf != 0) {
        const GLuint released = std::exchange(buf, 0u);
        glDeleteBuffers(1, &released);
    }
}

void deleteVao(GLuint &vao) noexcept {
    if (vao != 0) {
        const GLuint released = std::exchange(vao, 0u);
        glDeleteVertexArrays(1, &released);
    }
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

struct LightPyramidData {
    bool valid = false;
    glm::vec3 minBounds{0.0f};
    glm::vec3 maxBounds{0.0f};
    std::array<Plane, 6> planes{};
};

[[nodiscard]] LightPyramidData buildLightToNearPlanePyramid(const glm::mat4 &mvp, const glm::vec3 &lightObj) noexcept {
    LightPyramidData out{};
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
            return out;
        }
        c[i] = glm::vec3(clip) / clip.w;
        pyrMin = glm::min(pyrMin, c[i]);
        pyrMax = glm::max(pyrMax, c[i]);
    }
    pyrMin -= glm::vec3(kPyramidPlaneMargin);
    pyrMax += glm::vec3(kPyramidPlaneMargin);

    glm::vec3 nBase = glm::cross(c[1] - c[0], c[2] - c[0]);
    const float nBaseLen = glm::length(nBase);
    if (nBaseLen < 1e-8f) {
        return out;
    }
    nBase /= nBaseLen;
    const float sideLight = glm::dot(nBase, lightObj - c[0]);
    if (std::abs(sideLight) <= kPyramidPlaneMargin) {
        return out;
    }
    if (sideLight > 0.0f) {
        nBase = -nBase;
    }
    out.planes[0] = Plane{.normal = nBase, .d = -glm::dot(nBase, c[0])};
    out.planes[1] = Plane{.normal = -nBase, .d = glm::dot(nBase, lightObj)};

    const glm::vec3 pyramidCenter = 0.5f * lightObj + 0.125f * (c[0] + c[1] + c[2] + c[3]);
    for (size_t i = 0uz; i < 4uz; i++) {
        const glm::vec3 &a = c[i];
        const glm::vec3 &b = c[(i + 1uz) % 4uz];
        glm::vec3 n = glm::cross(a - lightObj, b - lightObj);
        const float len = glm::length(n);
        if (len < 1e-8f) {
            return out;
        }
        n /= len;
        if (glm::dot(n, pyramidCenter - lightObj) > 0.0f) {
            n = -n;
        }
        out.planes[2uz + i] = Plane{.normal = n, .d = -glm::dot(n, lightObj)};
    }

    out.valid = true;
    out.minBounds = pyrMin;
    out.maxBounds = pyrMax;
    return out;
}

} // namespace

void ZPPlusPipeline::ensureInitialized(const Mesh &mesh) {
    if (initialized) {
        return;
    }

    nearCapCullShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/ZPPlus/ZPPlusNearCapCull.comp");
    nearCapShader = ShaderProgram::load("Shaders/ShadowVolumes/ZPPlus/ZPPlusNearCap.vert",
                                        "Shaders/ShadowVolumes/Stencil/Extrude.frag");
    extrudeShader = ShaderProgram::loadCompute("Shaders/ShadowVolumes/ZPPlus/ZPPlusExtrude.comp");
    drawShader = ShaderProgram::load("Shaders/ShadowVolumes/ZPPlus/ZPPlusDraw.vert",
                                     "Shaders/ShadowVolumes/Stencil/Extrude.frag");

    buildSceneBuffers(mesh);
    initialized = true;
}

void ZPPlusPipeline::buildSceneBuffers(const Mesh &mesh) {
    triCount = 0u;
    closedClusterCount = 0u;
    openClusterCount = 0u;
    totalClusterCount = 0u;
    maxVertexCapacity = 0u;

    const WeldedAdjacencyData adj = buildWeldedAdjacency(mesh);
    const size_t numTris = adj.validTris.size();
    const auto &pts = mesh.getPointCloud();
    const size_t numVerts = pts.size() / 3uz;
    if (numTris == 0uz || numVerts == 0uz) {
        return;
    }

    const std::vector<std::uint8_t> isClosedOutward = classifyClosedOutwardTriangles(adj, pts);

    std::vector<glm::vec4> positions;
    positions.reserve(numVerts);
    for (size_t i = 0uz; i < numVerts; i++) {
        positions.emplace_back(pts[i * 3uz + 0uz], pts[i * 3uz + 1uz], pts[i * 3uz + 2uz], 1.0f);
    }

    std::vector<TriBound> triBounds(numTris);
    std::vector<std::uint32_t> closedTriIds;
    std::vector<std::uint32_t> openTriIds;
    closedTriIds.reserve(numTris);
    openTriIds.reserve(numTris);

    std::vector<GpuTri> gpuTris;
    gpuTris.reserve(numTris);

    for (size_t t = 0uz; t < numTris; t++) {
        const auto &tri = adj.validTris[t];
        const glm::vec3 p0(positions[tri[0]]);
        const glm::vec3 p1(positions[tri[1]]);
        const glm::vec3 p2(positions[tri[2]]);
        const glm::vec3 minB = glm::min(glm::min(p0, p1), p2);
        const glm::vec3 maxB = glm::max(glm::max(p0, p1), p2);
        triBounds[t] = TriBound{
            .minB = minB,
            .maxB = maxB,
            .centroid = 0.5f * (minB + maxB),
        };

        const bool closed = (isClosedOutward[t] != 0u);
        if (closed) {
            closedTriIds.push_back(static_cast<std::uint32_t>(t));
        } else {
            openTriIds.push_back(static_cast<std::uint32_t>(t));
        }

        gpuTris.push_back(GpuTri{
            .v0 = tri[0],
            .v1 = tri[1],
            .v2 = tri[2],
            .opp0 = adj.adjOpp[t * 3uz + 0uz],
            .opp1 = adj.adjOpp[t * 3uz + 1uz],
            .opp2 = adj.adjOpp[t * 3uz + 2uz],
            .isClosedOutward = closed ? 1u : 0u,
            .pad = 0u,
        });
    }

    std::vector<std::uint32_t> nearCapIndices;
    nearCapIndices.reserve(numTris * 3uz);
    std::vector<GpuCluster> clusters;
    clusters.reserve((numTris / kMaxClusterTris) + 16uz);

    auto partitionIntoClusters = [&](std::vector<std::uint32_t> &triIds, std::uint32_t isClosedFlag) {
        if (triIds.empty()) {
            return;
        }
        const auto build = [&](const auto &self, size_t begin, size_t end, int depth) -> void {
            glm::vec3 minB = triBounds[triIds[begin]].minB;
            glm::vec3 maxB = triBounds[triIds[begin]].maxB;
            glm::vec3 cMin = triBounds[triIds[begin]].centroid;
            glm::vec3 cMax = cMin;
            for (size_t i = begin + 1uz; i < end; i++) {
                const TriBound &tb = triBounds[triIds[i]];
                minB = glm::min(minB, tb.minB);
                maxB = glm::max(maxB, tb.maxB);
                cMin = glm::min(cMin, tb.centroid);
                cMax = glm::max(cMax, tb.centroid);
            }

            const size_t count = end - begin;
            if (depth >= kMaxClusterDepth || count <= kMaxClusterTris) {
                const auto firstIndex = static_cast<std::uint32_t>(nearCapIndices.size());
                for (size_t i = begin; i < end; i++) {
                    const auto &tri = adj.validTris[triIds[i]];
                    nearCapIndices.push_back(tri[0]);
                    nearCapIndices.push_back(tri[1]);
                    nearCapIndices.push_back(tri[2]);
                }
                clusters.push_back(GpuCluster{
                    .minBounds = glm::vec4(minB, 0.0f),
                    .maxBounds = glm::vec4(maxB, 0.0f),
                    .indexCount = static_cast<std::uint32_t>(count * 3uz),
                    .firstIndex = firstIndex,
                    .isClosed = isClosedFlag,
                    .pad = 0u,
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
            std::nth_element(triIds.begin() + static_cast<std::ptrdiff_t>(begin),
                             triIds.begin() + static_cast<std::ptrdiff_t>(mid),
                             triIds.begin() + static_cast<std::ptrdiff_t>(end),
                             [&triBounds, axis](std::uint32_t a, std::uint32_t b) {
                                 return triBounds[a].centroid[axis] < triBounds[b].centroid[axis];
                             });

            self(self, begin, mid, depth + 1);
            self(self, mid, end, depth + 1);
        };
        build(build, 0uz, triIds.size(), 0);
    };

    partitionIntoClusters(closedTriIds, 1u);
    closedClusterCount = static_cast<std::uint32_t>(clusters.size());
    partitionIntoClusters(openTriIds, 0u);
    totalClusterCount = static_cast<std::uint32_t>(clusters.size());
    openClusterCount = totalClusterCount - closedClusterCount;
    triCount = static_cast<std::uint32_t>(numTris);

    const size_t desiredCap = numTris * 18uz;
    maxVertexCapacity = static_cast<std::uint32_t>(std::clamp(desiredCap, kMinVertexCapacity, kMaxVertexCapacity));

    // Create OpenGL 4.5 DSA buffers and VAOs.
    glCreateBuffers(1, &positionVbo);
    const auto posBytes = std::as_bytes(std::span{positions});
    glNamedBufferStorage(positionVbo, static_cast<GLsizeiptr>(posBytes.size()), posBytes.data(), 0);

    glCreateBuffers(1, &nearCapEbo);
    const auto eboBytes = std::as_bytes(std::span{nearCapIndices});
    glNamedBufferStorage(nearCapEbo, static_cast<GLsizeiptr>(eboBytes.size()), eboBytes.data(), 0);

    glCreateVertexArrays(1, &nearCapVao);
    glVertexArrayVertexBuffer(nearCapVao, 0u, positionVbo, 0, static_cast<GLsizei>(sizeof(glm::vec4)));
    glVertexArrayAttribFormat(nearCapVao, 0u, 3, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(nearCapVao, 0u, 0u);
    glEnableVertexArrayAttrib(nearCapVao, 0u);
    glVertexArrayElementBuffer(nearCapVao, nearCapEbo);

    glCreateBuffers(1, &clustersBuffer);
    const auto clusterBytes = std::as_bytes(std::span{clusters});
    glNamedBufferStorage(clustersBuffer, static_cast<GLsizeiptr>(clusterBytes.size()), clusterBytes.data(), 0);

    glCreateBuffers(1, &nearCapCmdsBuffer);
    const auto cmdSizeBytes =
        static_cast<GLsizeiptr>(static_cast<size_t>(totalClusterCount) * sizeof(DrawElementsIndirectCommand));
    glNamedBufferStorage(nearCapCmdsBuffer, cmdSizeBytes, nullptr, 0);

    glCreateBuffers(1, &trisBuffer);
    const auto triBytes = std::as_bytes(std::span{gpuTris});
    glNamedBufferStorage(trisBuffer, static_cast<GLsizeiptr>(triBytes.size()), triBytes.data(), 0);

    glCreateBuffers(1, &drawCmdBuffer);
    constexpr std::array<std::uint32_t, 4> kInitDrawCmd{0u, 1u, 0u, 0u};
    glNamedBufferStorage(drawCmdBuffer, static_cast<GLsizeiptr>(sizeof(kInitDrawCmd)), kInitDrawCmd.data(),
                         GL_DYNAMIC_STORAGE_BIT);

    glCreateBuffers(1, &outVerticesBuffer);
    const auto outBytes = static_cast<GLsizeiptr>(static_cast<size_t>(maxVertexCapacity) * sizeof(glm::vec4));
    glNamedBufferStorage(outVerticesBuffer, outBytes, nullptr, 0);

    glCreateVertexArrays(1, &emptyVao);
}

void ZPPlusPipeline::renderShadowVolumes(AppContext &ctx, GLuint stencilFbo, const glm::vec3 &lightWorld,
                                         const glm::mat4 &view, const glm::mat4 &model, const glm::mat4 &mvp,
                                         const glm::vec3 &lightObj) {
    if (triCount == 0u || totalClusterCount == 0u || maxVertexCapacity == 0u || ctx.windowHeight <= 0) {
        return;
    }

    // Sheared light frustum setup (Hornus et al., I3D 2005, Section 3.1).
    const glm::vec3 delta = glm::vec3(view * glm::vec4(lightWorld, 1.0f));
    const float aspect = static_cast<float>(ctx.windowWidth) / static_cast<float>(ctx.windowHeight);
    const float cHeight = 2.0f * ctx.zNear * std::tan(glm::radians(ctx.fov * 0.5f));
    const float cWidth = cHeight * aspect;
    const float dSigned = delta.z + ctx.zNear;
    const float lFar = std::abs(dSigned);
    const float alpha = (dSigned > 0.0f) ? 1.0f : -1.0f;

    const bool useZFailFallback = (lFar < kMinLightToNearPlaneDist) || (cWidth <= 1e-6f) || (cHeight <= 1e-6f);

    glm::mat4 lightMV(1.0f);
    glm::mat4 lightP(1.0f);
    glm::mat4 lightMVP(1.0f);
    LightPyramidData pyramid{};

    if (!useZFailFallback) {
        const glm::mat4 trans = glm::translate(glm::mat4(1.0f), -delta);
        glm::mat4 orient(1.0f);
        if (alpha < 0.0f) {
            orient[0][0] = -1.0f;
            orient[2][2] = -1.0f;
        }
        lightMV = orient * trans * view * model;

        const float lNear = std::max(1e-4f, 0.05f * lFar);
        lightP = glm::mat4(0.0f);
        lightP[0][0] = (2.0f * alpha * lFar) / cWidth;
        lightP[1][1] = (2.0f * lFar) / cHeight;
        lightP[2][0] = (-2.0f * delta.x) / cWidth;
        lightP[2][1] = (-2.0f * delta.y) / cHeight;
        lightP[2][2] = (lNear + lFar) / (lNear - lFar);
        lightP[2][3] = -1.0f;
        lightP[3][2] = (2.0f * lNear * lFar) / (lNear - lFar);
        lightMVP = lightP * lightMV;

        pyramid = buildLightToNearPlanePyramid(mvp, lightObj);
    }

    // GPU Shadow Prep: cluster frustum cull for near-cap + compute shadow volume extrusion.
    beginShadowPrepGpuTiming();

    if (!useZFailFallback) {
        nearCapCullShader.use();
        glUniform1ui(nearCapCullShader.uniformLocation("clusterCount"), totalClusterCount);
        nearCapCullShader.setUniform("forceAllVisible", pyramid.valid ? 0 : 1);
        nearCapCullShader.setUniform("pyrMin", glm::vec4(pyramid.minBounds, 0.0f));
        nearCapCullShader.setUniform("pyrMax", glm::vec4(pyramid.maxBounds, 0.0f));
        nearCapCullShader.setUniform("planeMargin", kPyramidPlaneMargin);

        std::array<glm::vec4, 6> planeVecs{};
        for (size_t i = 0uz; i < 6uz; i++) {
            planeVecs[i] = glm::vec4(pyramid.planes[i].normal, pyramid.planes[i].d);
        }
        nearCapCullShader.setUniformArray("pyramidPlanes", std::span{planeVecs});

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, clustersBuffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, nearCapCmdsBuffer);
        glDispatchCompute((totalClusterCount + 63u) / 64u, 1u, 1u);
    }

    constexpr std::array<std::uint32_t, 4> kResetDraw{0u, 1u, 0u, 0u};
    glNamedBufferSubData(drawCmdBuffer, 0, static_cast<GLsizeiptr>(sizeof(kResetDraw)), kResetDraw.data());

    extrudeShader.use();
    extrudeShader.setUniform("MVP", mvp);
    extrudeShader.setUniform("lightMVP", lightMVP);
    extrudeShader.setUniform("lightPosition", lightObj);
    glUniform1ui(extrudeShader.uniformLocation("triCount"), triCount);
    glUniform1ui(extrudeShader.uniformLocation("maxVertexCapacity"), maxVertexCapacity);
    extrudeShader.setUniform("useZFailFallback", useZFailFallback ? 1 : 0);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, positionVbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, trisBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, drawCmdBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, outVerticesBuffer);
    glDispatchCompute((triCount + 127u) / 128u, 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);

    endShadowPrepGpuTiming();

    glBindFramebuffer(GL_FRAMEBUFFER, stencilFbo);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glEnable(GL_STENCIL_TEST);
    glStencilMask(0xFF);
    glStencilFunc(GL_ALWAYS, 0, 0xFF);
    glDepthMask(GL_FALSE);

    // Pass 2a: GPU-culled sheared-frustum near-cap rasterization (initializes stencil buffer).
    if (!useZFailFallback) {
        glDisable(GL_DEPTH_TEST);
        glStencilOp(GL_INCR_WRAP, GL_INCR_WRAP, GL_INCR_WRAP);
        glEnable(GL_DEPTH_CLAMP);
        glEnable(GL_CLIP_DISTANCE0);
        glEnable(GL_CLIP_DISTANCE1);

        nearCapShader.use();
        nearCapShader.setUniform("lightMV", lightMV);
        nearCapShader.setUniform("lightP", lightP);
        nearCapShader.setUniform("lFar", lFar);

        glBindVertexArray(nearCapVao);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, nearCapCmdsBuffer);

        if (closedClusterCount > 0u) {
            glEnable(GL_CULL_FACE);
            glCullFace(alpha > 0.0f ? GL_BACK : GL_FRONT);
            glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, nullptr,
                                        static_cast<GLsizei>(closedClusterCount), 0);
        }

        if (openClusterCount > 0u) {
            glDisable(GL_CULL_FACE);
            const auto openOffset =
                static_cast<std::uintptr_t>(closedClusterCount) * sizeof(DrawElementsIndirectCommand);
            glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, std::bit_cast<const void *>(openOffset),
                                        static_cast<GLsizei>(openClusterCount), 0);
        }

        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
        glBindVertexArray(0);
        glDisable(GL_CULL_FACE);
        glDisable(GL_CLIP_DISTANCE0);
        glDisable(GL_CLIP_DISTANCE1);
        glDisable(GL_DEPTH_CLAMP);
    }

    // Pass 2b: Indirect stencil shadow volume pass (Z-Pass for ZP+, Z-Fail for fallback).
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDisable(GL_CULL_FACE);
    glStencilFunc(GL_ALWAYS, 0, 0xFF);

    if (!useZFailFallback) {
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
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
}

void ZPPlusPipeline::cleanup() noexcept {
    deleteBuffer(positionVbo);
    deleteBuffer(nearCapEbo);
    deleteVao(nearCapVao);
    deleteBuffer(clustersBuffer);
    deleteBuffer(nearCapCmdsBuffer);
    deleteBuffer(trisBuffer);
    deleteBuffer(drawCmdBuffer);
    deleteBuffer(outVerticesBuffer);
    deleteVao(emptyVao);

    triCount = 0u;
    closedClusterCount = 0u;
    openClusterCount = 0u;
    totalClusterCount = 0u;
    maxVertexCapacity = 0u;

    if (std::exchange(initialized, false)) {
        nearCapCullShader.reset();
        nearCapShader.reset();
        extrudeShader.reset();
        drawShader.reset();
    }
}
