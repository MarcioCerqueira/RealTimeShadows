#include "SPSMPipeline.h"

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

constexpr GLenum kGlConservativeRasterizationNv = 0x9346;
constexpr size_t kDrawCountOffsetBytes = 32uz;

struct SPSMParamsGpu {
    std::uint32_t minTanXBits = 0u;
    std::uint32_t maxTanXBits = 0u;
    std::uint32_t minTanYBits = 0u;
    std::uint32_t maxTanYBits = 0u;
    std::uint32_t maxRecvEyeZBits = 0u;
    std::uint32_t validSampleCount = 0u;
    std::uint32_t pad0 = 0u;
    std::uint32_t pad1 = 0u;
    // DrawArraysIndirectCommand at byte offset 32
    std::uint32_t drawCount = 0u;
    std::uint32_t drawInstanceCount = 1u;
    std::uint32_t drawFirst = 0u;
    std::uint32_t drawBaseInstance = 0u;
    glm::mat4 lightProj{1.0f};
    glm::mat4 lightMVP{1.0f};
    float lightNear = 0.05f;
    float lightFar = 1.0f;
    float pad2 = 0.0f;
    float pad3 = 0.0f;
};

static_assert(sizeof(SPSMParamsGpu) == 192uz);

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

void deleteVao(GLuint &vao) noexcept {
    if (vao != 0u) {
        const GLuint released = std::exchange(vao, 0u);
        glDeleteVertexArrays(1, &released);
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

void createLightTarget(int size, std::string_view label, GLuint &depthTex, GLuint &triIdTex, GLuint &fbo) {
    deleteFramebuffer(fbo);
    deleteTexture(depthTex);
    deleteTexture(triIdTex);

    glGenTextures(1, &depthTex);
    glBindTexture(GL_TEXTURE_2D, depthTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, size, size, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glGenTextures(1, &triIdTex);
    glBindTexture(GL_TEXTURE_2D, triIdTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32UI, size, size, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depthTex, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, triIdTex, 0);
    const GLenum drawBuf = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &drawBuf);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        throw std::runtime_error(std::format("SPSM {} light framebuffer incomplete: 0x{:x}", label, status));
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

SPSMPipeline::~SPSMPipeline() {
    cleanup();
}

void SPSMPipeline::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    hasNvConservativeRaster = (glewIsSupported("GL_NV_conservative_raster") == GL_TRUE);

    boundsShader = ShaderProgram::loadCompute("Shaders/HardShadows/SPSM/SPSMBounds.comp");
    finalizeFrustumShader = ShaderProgram::loadCompute("Shaders/HardShadows/SPSM/SPSMFinalizeFrustum.comp");
    stdLightPassShader =
        ShaderProgram::load("Shaders/HardShadows/SPSM/SPSMLight.vert", "Shaders/HardShadows/SPSM/SPSMLight.frag");
    if (hasNvConservativeRaster) {
        consLightPassShader = ShaderProgram::load("Shaders/HardShadows/SPSM/SPSMLight.vert",
                                                  "Shaders/HardShadows/SPSM/SPSMConsLightNV.frag");
    } else {
        consLightPassShader = ShaderProgram::load("Shaders/HardShadows/SPSM/SPSMLight.vert",
                                                  "Shaders/HardShadows/SPSM/SPSMConsLight.geom",
                                                  "Shaders/HardShadows/SPSM/SPSMConsLightFallback.frag");
    }
    resolveFastShader = ShaderProgram::loadFullscreen("Shaders/HardShadows/SPSM/SPSMResolveFast.frag");
    resolveBoundaryShader = ShaderProgram::load("Shaders/HardShadows/SPSM/SPSMResolveBoundary.vert",
                                                "Shaders/HardShadows/SPSM/SPSMResolveBoundary.frag");

    allocateBuffer(spsmParamsBuf, static_cast<GLsizeiptr>(sizeof(SPSMParamsGpu)), nullptr, GL_DYNAMIC_DRAW);
    glGenVertexArrays(1, &emptyVao);

    uploadStaticMesh(*ctx.scene);
    ensureLightResources();
    ensureResolutionResources(ctx.windowWidth, ctx.windowHeight);

    const float sceneExtent = glm::length(ctx.sceneMaxBounds - ctx.sceneMinBounds);
    rayBias = std::max(1e-4f, sceneExtent * 2e-5f);

    initialized = true;
}

void SPSMPipeline::ensureResolutionResources(int width, int height) {
    const int safeW = std::max(1, width);
    const int safeH = std::max(1, height);
    if (safeW == cachedWidth && safeH == cachedHeight) {
        return;
    }

    cachedWidth = safeW;
    cachedHeight = safeH;
    maxBoundaryPixels = static_cast<std::uint32_t>(safeW) * static_cast<std::uint32_t>(safeH);
    allocateBuffer(boundaryPixelsBuf,
                   static_cast<GLsizeiptr>(static_cast<size_t>(maxBoundaryPixels) * sizeof(std::uint32_t)), nullptr,
                   GL_DYNAMIC_DRAW);
}

void SPSMPipeline::uploadStaticMesh(const Mesh &mesh) {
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

    // Preserve exact raw triangle index so gl_PrimitiveID maps 1-to-1 into sceneIndicesBuf.
    std::vector<glm::uvec4> rawTris(std::max<size_t>(1uz, rawTriCount), glm::uvec4(0u));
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
    }

    numTriangles = static_cast<std::uint32_t>(rawTriCount);

    allocateBuffer(scenePositionsBuf, static_cast<GLsizeiptr>(positions.size() * sizeof(glm::vec4)), positions.data(),
                   GL_STATIC_DRAW);
    allocateBuffer(sceneIndicesBuf, static_cast<GLsizeiptr>(rawTris.size() * sizeof(glm::uvec4)), rawTris.data(),
                   GL_STATIC_DRAW);
}

void SPSMPipeline::ensureLightResources() {
    createLightTarget(shadowMapSize, "standard", spsmStdDepthTex, spsmStdTriIdTex, spsmStdFBO);
    createLightTarget(shadowMapSize, "conservative", spsmConsDepthTex, spsmConsTriIdTex, spsmConsFBO);
}

void SPSMPipeline::render(AppContext &ctx) {
    ensureResolutionResources(ctx.windowWidth, ctx.windowHeight);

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

    // 2. Reset frustum reduction header and indirect draw command (48 bytes).
    const std::array<std::uint32_t, 12> paramsHeader{{
        floatToOrderedUint(1e30f),
        floatToOrderedUint(-1e30f),
        floatToOrderedUint(1e30f),
        floatToOrderedUint(-1e30f),
        0u,
        0u,
        0u,
        0u,
        0u,
        1u,
        0u,
        0u,
    }};
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, spsmParamsBuf);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(sizeof(paramsHeader)), paramsHeader.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, spsmParamsBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, scenePositionsBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sceneIndicesBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, boundaryPixelsBuf);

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

    const GLuint zeroTriId = 0u;
    const float oneDepth = 1.0f;

    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);
    glDisable(GL_DEPTH_CLAMP);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glViewport(0, 0, shadowMapSize, shadowMapSize);

    // 5a. Pass A: standard (non-conservative) light-POV visibility buffer (Layer 0).
    glBindFramebuffer(GL_FRAMEBUFFER, spsmStdFBO);
    glClearBufferuiv(GL_COLOR, 0, &zeroTriId);
    glClearBufferfv(GL_DEPTH, 0, &oneDepth);

    stdLightPassShader.use();
    ctx.sceneBuffers.drawGeometryOnly();

    // 5b. Pass B: 2-layer conservative depth-peeled visibility buffer (Layer 1, Early-Z enabled via depth_greater).
    glBindFramebuffer(GL_FRAMEBUFFER, spsmConsFBO);
    glClearBufferuiv(GL_COLOR, 0, &zeroTriId);
    glClearBufferfv(GL_DEPTH, 0, &oneDepth);

    consLightPassShader.use();
    consLightPassShader.bindTexture(11, "spsmStdTriIdTex", spsmStdTriIdTex);
    glBindSampler(11, 0);
    if (hasNvConservativeRaster) {
        setUintUniform(consLightPassShader, "numTriangles", numTriangles);
        glEnable(kGlConservativeRasterizationNv);
        ctx.sceneBuffers.drawGeometryOnly();
        glDisable(kGlConservativeRasterizationNv);
    } else {
        consLightPassShader.setUniform("spsmSize", shadowMapSize);
        ctx.sceneBuffers.drawGeometryOnly();
    }

    ShaderProgram::unbind();
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    endShadowPrepGpuTiming();

    const glm::vec3 eyeLightPos = worldToEyeLightPos(view, lightWorld);

    // 6a. Fast fullscreen resolve pass (zero local arrays) + boundary pixel compaction.
    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);

    resolveFastShader.use();
    resolveFastShader.bindTexture(8, "vertexMap", ctx.gBufferVertexTex.id());
    resolveFastShader.bindTexture(9, "normalMap", ctx.gBufferNormalTex.id());
    resolveFastShader.bindTexture(10, "colorMap", ctx.gBufferColorTex.id());
    resolveFastShader.bindTexture(11, "spsmStdTriIdTex", spsmStdTriIdTex);
    resolveFastShader.bindTexture(12, "spsmStdDepthTex", spsmStdDepthTex);
    resolveFastShader.bindTexture(13, "spsmConsTriIdTex", spsmConsTriIdTex);
    resolveFastShader.bindTexture(14, "spsmConsDepthTex", spsmConsDepthTex);
    for (GLuint unit = 8u; unit <= 14u; unit++) {
        glBindSampler(unit, 0);
    }

    resolveFastShader.setUniform("MV", mv);
    resolveFastShader.setUniform("lightViewModel", lightViewModel);
    resolveFastShader.setUniform("normalMatrix", normalMatrix);
    resolveFastShader.setUniform("lightPosition", eyeLightPos);
    resolveFastShader.setUniform("lightPosObj", lightPosObj);
    resolveFastShader.setUniform("shadowIntensity", ctx.shadowIntensity);
    resolveFastShader.setUniform("rayBias", rayBias);
    resolveFastShader.setUniform("rayBiasSq", rayBias * rayBias);
    resolveFastShader.setUniform("windowWidth", ctx.windowWidth);
    resolveFastShader.setUniform("windowHeight", ctx.windowHeight);
    resolveFastShader.setUniform("spsmSize", shadowMapSize);
    setUintUniform(resolveFastShader, "numTriangles", numTriangles);
    setUintUniform(resolveFastShader, "maxBoundaryPixels", maxBoundaryPixels);
    ctx.fullscreenQuad.draw();

    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);

    // 6b. Indirect boundary-only Stage 2/3 resolve pass (GL_POINTS over compacted boundary pixels).
    resolveBoundaryShader.use();
    resolveBoundaryShader.bindTexture(8, "vertexMap", ctx.gBufferVertexTex.id());
    resolveBoundaryShader.bindTexture(9, "normalMap", ctx.gBufferNormalTex.id());
    resolveBoundaryShader.bindTexture(10, "colorMap", ctx.gBufferColorTex.id());
    resolveBoundaryShader.bindTexture(11, "spsmStdTriIdTex", spsmStdTriIdTex);
    resolveBoundaryShader.bindTexture(12, "spsmStdDepthTex", spsmStdDepthTex);
    resolveBoundaryShader.bindTexture(13, "spsmConsTriIdTex", spsmConsTriIdTex);
    resolveBoundaryShader.bindTexture(14, "spsmConsDepthTex", spsmConsDepthTex);
    for (GLuint unit = 8u; unit <= 14u; unit++) {
        glBindSampler(unit, 0);
    }

    resolveBoundaryShader.setUniform("MV", mv);
    resolveBoundaryShader.setUniform("lightViewModel", lightViewModel);
    resolveBoundaryShader.setUniform("normalMatrix", normalMatrix);
    resolveBoundaryShader.setUniform("lightPosition", eyeLightPos);
    resolveBoundaryShader.setUniform("lightPosObj", lightPosObj);
    resolveBoundaryShader.setUniform("shadowIntensity", ctx.shadowIntensity);
    resolveBoundaryShader.setUniform("rayBias", rayBias);
    resolveBoundaryShader.setUniform("rayBiasSq", rayBias * rayBias);
    resolveBoundaryShader.setUniform("windowWidth", ctx.windowWidth);
    resolveBoundaryShader.setUniform("windowHeight", ctx.windowHeight);
    resolveBoundaryShader.setUniform("spsmSize", shadowMapSize);
    setUintUniform(resolveBoundaryShader, "numTriangles", numTriangles);

    glPointSize(1.0f);
    glBindVertexArray(emptyVao);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, spsmParamsBuf);
    glDrawArraysIndirect(GL_POINTS, reinterpret_cast<const void *>(kDrawCountOffsetBytes));
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
    glBindVertexArray(0);

    ShaderProgram::unbind();
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
}

void SPSMPipeline::cleanup() noexcept {
    if (!initialized) {
        return;
    }

    boundsShader.reset();
    finalizeFrustumShader.reset();
    stdLightPassShader.reset();
    consLightPassShader.reset();
    resolveFastShader.reset();
    resolveBoundaryShader.reset();

    deleteBuffer(spsmParamsBuf);
    deleteBuffer(scenePositionsBuf);
    deleteBuffer(sceneIndicesBuf);
    deleteBuffer(boundaryPixelsBuf);

    deleteFramebuffer(spsmStdFBO);
    deleteTexture(spsmStdDepthTex);
    deleteTexture(spsmStdTriIdTex);

    deleteFramebuffer(spsmConsFBO);
    deleteTexture(spsmConsDepthTex);
    deleteTexture(spsmConsTriIdTex);

    deleteVao(emptyVao);

    cachedWidth = 0;
    cachedHeight = 0;
    maxBoundaryPixels = 0u;
    numTriangles = 0u;
    hasNvConservativeRaster = false;
    initialized = false;
}
