#include "RGSMPipeline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include "AppUtils.h"

namespace {

struct RGSMParamsGpu {
    std::uint32_t minTanXBits = 0u;
    std::uint32_t maxTanXBits = 0u;
    std::uint32_t minTanYBits = 0u;
    std::uint32_t maxTanYBits = 0u;
    std::uint32_t maxRecvEyeZBits = 0u;
    std::uint32_t validSampleCount = 0u;
    std::uint32_t pad0 = 0u;
    std::uint32_t pad1 = 0u;
    glm::mat4 lightProj{1.0f};
    glm::mat4 lightMVP{1.0f};
    float lightNear = 0.05f;
    float lightFar = 1.0f;
    float pad2 = 0.0f;
    float pad3 = 0.0f;
};

static_assert(sizeof(RGSMParamsGpu) == 176uz);

struct PosKey {
    std::uint32_t x = 0u;
    std::uint32_t y = 0u;
    std::uint32_t z = 0u;

    bool operator==(const PosKey &) const = default;
    auto operator<=>(const PosKey &) const = default;
};

struct VertexKeyEntry {
    PosKey key;
    std::uint32_t origIdx = 0u;
};

struct TriHalfEdge {
    std::uint32_t lo = 0u;
    std::uint32_t hi = 0u;
    std::uint32_t rawTriIdx = 0u;
    std::uint8_t localEdge = 0u;
    std::uint8_t reversed = 0u;
};

[[nodiscard]] std::uint32_t canonicalFloatBits(float f) noexcept {
    return std::bit_cast<std::uint32_t>(f == 0.0f ? 0.0f : f);
}

[[nodiscard]] std::uint32_t floatToOrderedUint(float f) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    return u ^ (((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u);
}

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

void allocateBuffer(GLuint &buf, GLsizeiptr sizeBytes, const void *data, GLenum usage) {
    if (buf == 0u) {
        glGenBuffers(1, &buf);
    }
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeBytes, data, usage);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

void setUintUniform(const ShaderProgram &shader, std::string_view name, std::uint32_t value) {
    if (const GLint loc = shader.uniformLocation(name); loc != -1) {
        glUniform1ui(loc, value);
    }
}

[[nodiscard]] float computeSceneLightNear(const AppContext &ctx, const glm::mat4 &lightViewModel) noexcept {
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

    float minEyeZ = 1e30f;
    for (const glm::vec3 &c : corners) {
        const float eyeZ = -(lightViewModel * glm::vec4(c, 1.0f)).z;
        minEyeZ = std::min(minEyeZ, eyeZ);
    }

    return std::max(0.05f, minEyeZ * 0.5f);
}

} // namespace

RGSMPipeline::~RGSMPipeline() {
    cleanup();
}

void RGSMPipeline::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    boundsShader = ShaderProgram::loadCompute("Shaders/HardShadows/RGSM/RGSMBounds.comp");
    finalizeFrustumShader = ShaderProgram::loadCompute("Shaders/HardShadows/RGSM/RGSMFinalizeFrustum.comp");
    lightPassShader =
        ShaderProgram::load("Shaders/HardShadows/RGSM/RGSMLight.vert", "Shaders/HardShadows/RGSM/RGSMLight.frag");
    resolveShader = ShaderProgram::loadFullscreen("Shaders/HardShadows/RGSM/RGSMResolve.frag");

    allocateBuffer(rgsmParamsBuf, static_cast<GLsizeiptr>(sizeof(RGSMParamsGpu)), nullptr, GL_DYNAMIC_DRAW);

    uploadStaticMesh(*ctx.scene);
    ensureLightResources();

    const float sceneExtent = glm::length(ctx.sceneMaxBounds - ctx.sceneMinBounds);
    rayBias = std::max(1e-4f, sceneExtent * 2e-5f);

    initialized = true;
}

void RGSMPipeline::uploadStaticMesh(const Mesh &mesh) {
    const auto &pts = mesh.getPointCloud();
    const auto &indices = mesh.getIndices();
    const size_t numVertices = pts.size() / 3uz;
    const size_t rawTriCount = indices.size() / 3uz;

    std::vector<glm::vec4> positions;
    positions.reserve(std::max<size_t>(1uz, numVertices));
    for (size_t i = 0uz; i < numVertices; i++) {
        positions.emplace_back(pts[i * 3uz + 0uz], pts[i * 3uz + 1uz], pts[i * 3uz + 2uz], 1.0f);
    }
    if (positions.empty()) {
        positions.emplace_back(0.0f, 0.0f, 0.0f, 1.0f);
    }

    // Weld vertices by canonical object-space float bits so UV/normal seams share adjacency edges.
    std::vector<std::uint32_t> weldId(numVertices, 0u);
    if (numVertices > 0uz) {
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

        std::uint32_t canonicalIdx = sortedVerts[0].origIdx;
        weldId[canonicalIdx] = canonicalIdx;
        for (size_t i = 1uz; i < sortedVerts.size(); i++) {
            if (sortedVerts[i].key != sortedVerts[i - 1uz].key) {
                canonicalIdx = sortedVerts[i].origIdx;
            }
            weldId[sortedVerts[i].origIdx] = canonicalIdx;
        }
    }

    // Preserve exact raw triangle index so gl_PrimitiveID maps 1-to-1 into sceneIndicesBuf and triAdjacencyBuf.
    std::vector<glm::uvec4> rawTris(std::max<size_t>(1uz, rawTriCount), glm::uvec4(0u));
    std::vector<glm::uvec4> triAdjacency(std::max<size_t>(1uz, rawTriCount), glm::uvec4(0u));
    std::vector<TriHalfEdge> halfEdges;
    halfEdges.reserve(rawTriCount * 3uz);

    for (size_t t = 0uz; t < rawTriCount; t++) {
        const int i0 = indices[t * 3uz + 0uz];
        const int i1 = indices[t * 3uz + 1uz];
        const int i2 = indices[t * 3uz + 2uz];
        if (i0 < 0 || i1 < 0 || i2 < 0 || std::cmp_greater_equal(i0, numVertices) ||
            std::cmp_greater_equal(i1, numVertices) || std::cmp_greater_equal(i2, numVertices)) {
            continue;
        }
        if (i0 == i1 || i1 == i2 || i2 == i0) {
            continue;
        }

        rawTris[t] = glm::uvec4(static_cast<std::uint32_t>(i0), static_cast<std::uint32_t>(i1),
                                static_cast<std::uint32_t>(i2), 1u);

        const std::uint32_t w0 = weldId[static_cast<size_t>(i0)];
        const std::uint32_t w1 = weldId[static_cast<size_t>(i1)];
        const std::uint32_t w2 = weldId[static_cast<size_t>(i2)];
        if (w0 == w1 || w1 == w2 || w2 == w0) {
            continue;
        }

        const auto rawIdx = static_cast<std::uint32_t>(t);
        const auto pushEdge = [&halfEdges, rawIdx](std::uint32_t a, std::uint32_t b, std::uint8_t localEdge) {
            halfEdges.push_back(TriHalfEdge{
                .lo = std::min(a, b),
                .hi = std::max(a, b),
                .rawTriIdx = rawIdx,
                .localEdge = localEdge,
                .reversed = static_cast<std::uint8_t>(a > b ? 1u : 0u),
            });
        };
        pushEdge(w0, w1, 0u);
        pushEdge(w1, w2, 1u);
        pushEdge(w2, w0, 2u);
    }

    std::ranges::sort(halfEdges, [](const TriHalfEdge &a, const TriHalfEdge &b) {
        if (a.lo != b.lo) {
            return a.lo < b.lo;
        }
        if (a.hi != b.hi) {
            return a.hi < b.hi;
        }
        return a.reversed < b.reversed;
    });

    const auto linkPair = [&triAdjacency](const TriHalfEdge &a, const TriHalfEdge &b) {
        if (a.rawTriIdx == b.rawTriIdx) {
            return;
        }
        triAdjacency[a.rawTriIdx][static_cast<int>(a.localEdge)] = b.rawTriIdx + 1u;
        triAdjacency[b.rawTriIdx][static_cast<int>(b.localEdge)] = a.rawTriIdx + 1u;
    };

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

        const size_t fwdCount = mid - start;
        const size_t revCount = end - mid;
        const size_t oppPairs = std::min(fwdCount, revCount);
        for (size_t k = 0uz; k < oppPairs; k++) {
            linkPair(halfEdges[start + k], halfEdges[mid + k]);
        }

        // Pair any remaining same-winding edges across flipped-normal seams 1-to-1.
        if (fwdCount > oppPairs + 1uz) {
            for (size_t k = oppPairs; k + 1uz < fwdCount; k += 2uz) {
                linkPair(halfEdges[start + k], halfEdges[start + k + 1uz]);
            }
        } else if (revCount > oppPairs + 1uz) {
            for (size_t k = oppPairs; k + 1uz < revCount; k += 2uz) {
                linkPair(halfEdges[mid + k], halfEdges[mid + k + 1uz]);
            }
        }
        start = end;
    }

    numTriangles = static_cast<std::uint32_t>(rawTriCount);

    allocateBuffer(scenePositionsBuf, static_cast<GLsizeiptr>(positions.size() * sizeof(glm::vec4)), positions.data(),
                   GL_STATIC_DRAW);
    allocateBuffer(sceneIndicesBuf, static_cast<GLsizeiptr>(rawTris.size() * sizeof(glm::uvec4)), rawTris.data(),
                   GL_STATIC_DRAW);
    allocateBuffer(triAdjacencyBuf, static_cast<GLsizeiptr>(triAdjacency.size() * sizeof(glm::uvec4)),
                   triAdjacency.data(), GL_STATIC_DRAW);
}

void RGSMPipeline::ensureLightResources() {
    deleteFramebuffer(rgsmLightFBO);
    deleteTexture(rgsmDepthTex);
    deleteTexture(rgsmTriIdTex);

    glGenTextures(1, &rgsmDepthTex);
    glBindTexture(GL_TEXTURE_2D, rgsmDepthTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, shadowMapSize, shadowMapSize, 0, GL_DEPTH_COMPONENT, GL_FLOAT,
                 nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glGenTextures(1, &rgsmTriIdTex);
    glBindTexture(GL_TEXTURE_2D, rgsmTriIdTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32UI, shadowMapSize, shadowMapSize, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

    glGenFramebuffers(1, &rgsmLightFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, rgsmLightFBO);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, rgsmDepthTex, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rgsmTriIdTex, 0);
    const GLenum drawBuf = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &drawBuf);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        throw std::runtime_error(std::format("RGSM light framebuffer incomplete: 0x{:x}", status));
    }
}

void RGSMPipeline::render(AppContext &ctx) {
    const glm::vec3 lightWorld = ctx.computeLightPosition();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    const glm::mat4 mv = view * model;
    const glm::mat3 normalMatrix = glm::inverseTranspose(glm::mat3(mv));
    const glm::vec3 lightPosObj = glm::vec3(glm::inverse(model) * glm::vec4(lightWorld, 1.0f));
    const glm::mat4 lightView = glm::lookAt(lightWorld, ctx.lightAt, ctx.lightUp);
    const glm::mat4 lightViewModel = lightView * model;
    const float sceneLightNear = computeSceneLightNear(ctx, lightViewModel);

    // 1. Camera G-Buffer pass (object-space position, normal + gl_FrontFacing, albedo).
    ctx.renderGBuffer(lightWorld);

    beginShadowPrepGpuTiming();

    // 2. Reset frustum reduction header.
    const std::array<std::uint32_t, 8> paramsHeader{{
        floatToOrderedUint(1e30f),
        floatToOrderedUint(-1e30f),
        floatToOrderedUint(1e30f),
        floatToOrderedUint(-1e30f),
        0u,
        0u,
        0u,
        0u,
    }};
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, rgsmParamsBuf);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(sizeof(paramsHeader)), paramsHeader.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, rgsmParamsBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, scenePositionsBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sceneIndicesBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, triAdjacencyBuf);

    const auto screenGroupsX = static_cast<GLuint>((ctx.windowWidth + 15) / 16);
    const auto screenGroupsY = static_cast<GLuint>((ctx.windowHeight + 15) / 16);

    // 3. Reduce tight light-space frustum bounds over visible front-facing camera samples.
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    boundsShader.use();
    boundsShader.bindTexture(8, "vertexMap", ctx.gBufferVertexTex.id());
    boundsShader.bindTexture(9, "normalMap", ctx.gBufferNormalTex.id());
    glBindSampler(8, 0);
    glBindSampler(9, 0);
    boundsShader.setUniform("lightViewModel", lightViewModel);
    boundsShader.setUniform("lightPosObj", lightPosObj);
    boundsShader.setUniform("rayBias", rayBias);
    boundsShader.setUniform("windowWidth", ctx.windowWidth);
    boundsShader.setUniform("windowHeight", ctx.windowHeight);
    glDispatchCompute(screenGroupsX, screenGroupsY, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // 4. Finalize asymmetric perspective light frustum.
    finalizeFrustumShader.use();
    finalizeFrustumShader.setUniform("lightViewModel", lightViewModel);
    finalizeFrustumShader.setUniform("sceneLightNear", sceneLightNear);
    glDispatchCompute(1u, 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // 5. Light-POV Visibility-Buffer pass storing 1-based Primitive ID (zero geometry shader).
    glBindFramebuffer(GL_FRAMEBUFFER, rgsmLightFBO);
    glViewport(0, 0, shadowMapSize, shadowMapSize);
    const GLuint zeroTriId = 0u;
    const float oneDepth = 1.0f;
    glClearBufferuiv(GL_COLOR, 0, &zeroTriId);
    glClearBufferfv(GL_DEPTH, 0, &oneDepth);

    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);
    glDisable(GL_DEPTH_CLAMP);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);

    lightPassShader.use();
    ctx.sceneBuffers.drawGeometryOnly();
    ShaderProgram::unbind();
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    endShadowPrepGpuTiming();

    // 6. Fullscreen analytical triangle-based reconstruction & Phong shading pass.
    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);

    resolveShader.use();
    resolveShader.bindTexture(8, "vertexMap", ctx.gBufferVertexTex.id());
    resolveShader.bindTexture(9, "normalMap", ctx.gBufferNormalTex.id());
    resolveShader.bindTexture(10, "colorMap", ctx.gBufferColorTex.id());
    resolveShader.bindTexture(11, "rgsmTriIdTex", rgsmTriIdTex);
    resolveShader.bindTexture(12, "rgsmDepthTex", rgsmDepthTex);
    for (GLuint unit = 8u; unit <= 12u; unit++) {
        glBindSampler(unit, 0);
    }

    resolveShader.setUniform("MV", mv);
    resolveShader.setUniform("lightViewModel", lightViewModel);
    resolveShader.setUniform("normalMatrix", normalMatrix);
    resolveShader.setUniform("lightPosition", worldToEyeLightPos(view, lightWorld));
    resolveShader.setUniform("lightPosObj", lightPosObj);
    resolveShader.setUniform("shadowIntensity", ctx.shadowIntensity);
    resolveShader.setUniform("rayBias", rayBias);
    resolveShader.setUniform("rayBiasSq", rayBias * rayBias);
    resolveShader.setUniform("windowWidth", ctx.windowWidth);
    resolveShader.setUniform("windowHeight", ctx.windowHeight);
    resolveShader.setUniform("rgsmSize", shadowMapSize);
    setUintUniform(resolveShader, "numTriangles", numTriangles);
    ctx.fullscreenQuad.draw();

    ShaderProgram::unbind();
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
}

void RGSMPipeline::cleanup() noexcept {
    if (!initialized) {
        return;
    }

    boundsShader.reset();
    finalizeFrustumShader.reset();
    lightPassShader.reset();
    resolveShader.reset();

    deleteBuffer(rgsmParamsBuf);
    deleteBuffer(scenePositionsBuf);
    deleteBuffer(sceneIndicesBuf);
    deleteBuffer(triAdjacencyBuf);

    deleteFramebuffer(rgsmLightFBO);
    deleteTexture(rgsmDepthTex);
    deleteTexture(rgsmTriIdTex);

    numTriangles = 0u;
    initialized = false;
}
