#include "AFSMPipeline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include "AppUtils.h"

namespace {

constexpr GLenum kGlConservativeRasterizationNv = 0x9346;
constexpr std::uint32_t kScanBlockSize = 512u;
constexpr size_t kDrawCountOffsetBytes = 32uz;

struct AFSMParamsGpu {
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

static_assert(sizeof(AFSMParamsGpu) == 192uz);

struct PreparedTriGpu {
    glm::vec4 v0;
    glm::vec4 v1;
    glm::vec4 v2;
    glm::vec4 e0;
    glm::vec4 e1;
    glm::vec4 e2;
};

static_assert(sizeof(PreparedTriGpu) == 96uz);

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

void clearBufferUInt(GLuint buf, std::uint32_t value) noexcept {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &value);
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

AFSMPipeline::~AFSMPipeline() {
    cleanup();
}

void AFSMPipeline::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    hasNvConservativeRaster = (glewIsSupported("GL_NV_conservative_raster") == GL_TRUE);

    boundsShader = ShaderProgram::loadCompute("Shaders/HardShadows/AFSM/AFSMBounds.comp");
    finalizeFrustumShader = ShaderProgram::loadCompute("Shaders/HardShadows/AFSM/AFSMFinalizeFrustum.comp");
    countCellsShader = ShaderProgram::loadCompute("Shaders/HardShadows/AFSM/AFSMCountCells.comp");
    scanBlockShader = ShaderProgram::loadCompute("Shaders/HardShadows/AFSM/AFSMScanBlock.comp");
    scanAddShader = ShaderProgram::loadCompute("Shaders/HardShadows/AFSM/AFSMScanAdd.comp");
    scatterShader = ShaderProgram::loadCompute("Shaders/HardShadows/AFSM/AFSMScatter.comp");
    fillDepthShader = ShaderProgram::loadFullscreen("Shaders/HardShadows/AFSM/AFSMFillDepth.frag");
    prepareTrisShader = ShaderProgram::loadCompute("Shaders/HardShadows/AFSM/AFSMPrepareTris.comp");
    if (hasNvConservativeRaster) {
        rasterShader =
            ShaderProgram::load("Shaders/HardShadows/AFSM/AFSMRaster.vert", "Shaders/HardShadows/AFSM/AFSMRaster.frag");
    } else {
        rasterShader = ShaderProgram::load("Shaders/HardShadows/AFSM/AFSMRaster.vert",
                                           "Shaders/HardShadows/AFSM/AFSMRasterConservative.geom",
                                           "Shaders/HardShadows/AFSM/AFSMRaster.frag");
    }
    resolveShader = ShaderProgram::loadFullscreen("Shaders/HardShadows/AFSM/AFSMResolve.frag");

    allocateBuffer(afsmParamsBuf, static_cast<GLsizeiptr>(sizeof(AFSMParamsGpu)), nullptr, GL_DYNAMIC_DRAW);
    glGenVertexArrays(1, &emptyVao);

    uploadStaticMesh(*ctx.scene);

    const float sceneExtent = glm::length(ctx.sceneMaxBounds - ctx.sceneMinBounds);
    rayBias = std::max(1e-4f, sceneExtent * 2e-5f);

    ensureResolutionResources(ctx.windowWidth, ctx.windowHeight);
    initialized = true;
}

void AFSMPipeline::uploadStaticMesh(const Mesh &mesh) {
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

    std::vector<glm::uvec4> validTris;
    validTris.reserve(std::max<size_t>(1uz, rawTriCount));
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
        validTris.emplace_back(static_cast<std::uint32_t>(i0), static_cast<std::uint32_t>(i1),
                               static_cast<std::uint32_t>(i2), 0u);
    }

    numTriangles = static_cast<std::uint32_t>(validTris.size());
    maxPreparedTris = numTriangles + std::max<std::uint32_t>(4096u, numTriangles / 4u);

    if (validTris.empty()) {
        validTris.emplace_back(0u, 0u, 0u, 0u);
    }

    allocateBuffer(scenePositionsBuf, static_cast<GLsizeiptr>(positions.size() * sizeof(glm::vec4)), positions.data(),
                   GL_STATIC_DRAW);
    allocateBuffer(sceneIndicesBuf, static_cast<GLsizeiptr>(validTris.size() * sizeof(glm::uvec4)), validTris.data(),
                   GL_STATIC_DRAW);
    allocateBuffer(preparedTrisBuf,
                   static_cast<GLsizeiptr>(static_cast<size_t>(maxPreparedTris) * sizeof(PreparedTriGpu)), nullptr,
                   GL_DYNAMIC_DRAW);
}

void AFSMPipeline::ensureResolutionResources(int width, int height) {
    const int safeW = std::max(1, width);
    const int safeH = std::max(1, height);
    const int targetGridSize = (safeW > 1920 || safeH > 1080) ? 2048 : 1024;

    if (safeW != cachedWidth || safeH != cachedHeight) {
        cachedWidth = safeW;
        cachedHeight = safeH;
        const std::uint32_t totalPixels = static_cast<std::uint32_t>(safeW) * static_cast<std::uint32_t>(safeH);
        maxSamples = totalPixels;
        visibilityWordCount = (totalPixels + 31u) / 32u;

        allocateBuffer(visibilityBitsBuf,
                       static_cast<GLsizeiptr>(static_cast<size_t>(visibilityWordCount) * sizeof(std::uint32_t)),
                       nullptr, GL_DYNAMIC_DRAW);
        allocateBuffer(samplesBuf, static_cast<GLsizeiptr>(static_cast<size_t>(maxSamples) * sizeof(glm::vec4)),
                       nullptr, GL_DYNAMIC_DRAW);
    }

    if (targetGridSize != gridSize) {
        gridSize = targetGridSize;
        gridCells = static_cast<std::uint32_t>(gridSize) * static_cast<std::uint32_t>(gridSize);
        l0Groups = (gridCells + kScanBlockSize - 1u) / kScanBlockSize;
        l1Groups = (l0Groups + kScanBlockSize - 1u) / kScanBlockSize;

        const auto cellBytes = static_cast<GLsizeiptr>(static_cast<size_t>(gridCells) * sizeof(std::uint32_t));
        allocateBuffer(cellCountBuf, cellBytes, nullptr, GL_DYNAMIC_DRAW);
        allocateBuffer(cellOffsetBuf, cellBytes, nullptr, GL_DYNAMIC_DRAW);
        allocateBuffer(cellWriteCursorBuf, cellBytes, nullptr, GL_DYNAMIC_DRAW);
        allocateBuffer(cellMaxZBitsBuf, cellBytes, nullptr, GL_DYNAMIC_DRAW);

        const auto l0Bytes = static_cast<GLsizeiptr>(static_cast<size_t>(l0Groups) * sizeof(std::uint32_t));
        const auto l1Bytes =
            static_cast<GLsizeiptr>(static_cast<size_t>(std::max<std::uint32_t>(1u, l1Groups)) * sizeof(std::uint32_t));
        allocateBuffer(scanBlockSums1Buf, l0Bytes, nullptr, GL_DYNAMIC_DRAW);
        allocateBuffer(scanBlockOffsets1Buf, l0Bytes, nullptr, GL_DYNAMIC_DRAW);
        allocateBuffer(scanBlockSums2Buf, l1Bytes, nullptr, GL_DYNAMIC_DRAW);
        allocateBuffer(scanBlockOffsets2Buf, l1Bytes, nullptr, GL_DYNAMIC_DRAW);

        deleteFramebuffer(izbDepthFBO);
        deleteTexture(izbDepthTex);

        glGenTextures(1, &izbDepthTex);
        glBindTexture(GL_TEXTURE_2D, izbDepthTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, gridSize, gridSize, 0, GL_DEPTH_COMPONENT, GL_FLOAT,
                     nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindTexture(GL_TEXTURE_2D, 0);

        glGenFramebuffers(1, &izbDepthFBO);
        glBindFramebuffer(GL_FRAMEBUFFER, izbDepthFBO);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, izbDepthTex, 0);
        glDrawBuffer(GL_NONE);
        glReadBuffer(GL_NONE);
        const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        if (status != GL_FRAMEBUFFER_COMPLETE) {
            throw std::runtime_error(std::format("AFSM IZB depth framebuffer incomplete: 0x{:x}", status));
        }
    }
}

void AFSMPipeline::render(AppContext &ctx) {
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

    // 2. Reset per-frame GPU headers, visibility bitmask (all lit = 1), cell counts, and max-Z depth bits.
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
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, afsmParamsBuf);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(sizeof(paramsHeader)), paramsHeader.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    clearBufferUInt(visibilityBitsBuf, 0xFFFFFFFFu);
    clearBufferUInt(cellCountBuf, 0u);
    clearBufferUInt(cellMaxZBitsBuf, 0u);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, afsmParamsBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, visibilityBitsBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, cellCountBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, cellOffsetBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, cellWriteCursorBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, cellMaxZBitsBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, samplesBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, scenePositionsBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, sceneIndicesBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, preparedTrisBuf);

    const auto screenGroupsX = static_cast<GLuint>((ctx.windowWidth + 15) / 16);
    const auto screenGroupsY = static_cast<GLuint>((ctx.windowHeight + 15) / 16);

    // 3. Cull back-facing pixels and reduce tight light-space frustum bounds over visible lit-candidate samples.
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

    // 4. Finalize asymmetric frustum projection and reset indirect draw command.
    finalizeFrustumShader.use();
    finalizeFrustumShader.setUniform("lightViewModel", lightViewModel);
    finalizeFrustumShader.setUniform("sceneLightNear", sceneLightNear);
    glDispatchCompute(1u, 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // 5. Count samples per cell and record per-cell max light-space depth.
    countCellsShader.use();
    countCellsShader.bindTexture(8, "vertexMap", ctx.gBufferVertexTex.id());
    countCellsShader.bindTexture(9, "normalMap", ctx.gBufferNormalTex.id());
    glBindSampler(8, 0);
    glBindSampler(9, 0);
    countCellsShader.setUniform("lightPosObj", lightPosObj);
    countCellsShader.setUniform("rayBias", rayBias);
    countCellsShader.setUniform("windowWidth", ctx.windowWidth);
    countCellsShader.setUniform("windowHeight", ctx.windowHeight);
    countCellsShader.setUniform("gridSize", gridSize);
    glDispatchCompute(screenGroupsX, screenGroupsY, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // 6. 3-level exclusive prefix sum over cell counts -> cellOffset + cellWriteCursor.
    scanBlockShader.use();
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, cellCountBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, cellOffsetBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, scanBlockSums1Buf);
    setUintUniform(scanBlockShader, "elementCount", gridCells);
    scanBlockShader.setUniform("writeBlockSums", 1);
    glDispatchCompute(l0Groups, 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, scanBlockSums1Buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, scanBlockOffsets1Buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, scanBlockSums2Buf);
    setUintUniform(scanBlockShader, "elementCount", l0Groups);
    scanBlockShader.setUniform("writeBlockSums", 1);
    glDispatchCompute(l1Groups, 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, scanBlockSums2Buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, scanBlockOffsets2Buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, scanBlockSums2Buf);
    setUintUniform(scanBlockShader, "elementCount", l1Groups);
    scanBlockShader.setUniform("writeBlockSums", 0);
    glDispatchCompute(1u, 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    scanAddShader.use();
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, scanBlockOffsets1Buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, scanBlockOffsets2Buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, cellWriteCursorBuf);
    setUintUniform(scanAddShader, "elementCount", l0Groups);
    scanAddShader.setUniform("copyToCursor", 0);
    glDispatchCompute(l1Groups, 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, cellOffsetBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, scanBlockOffsets1Buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, cellWriteCursorBuf);
    setUintUniform(scanAddShader, "elementCount", gridCells);
    scanAddShader.setUniform("copyToCursor", 1);
    glDispatchCompute(l0Groups, 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // Restore canonical SSBO bindings for scatter, depth fill, prepare, and raster passes.
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, cellCountBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, cellOffsetBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, cellWriteCursorBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, cellMaxZBitsBuf);

    // 7. Compact visible samples into flat per-cell lists.
    scatterShader.use();
    scatterShader.bindTexture(8, "vertexMap", ctx.gBufferVertexTex.id());
    scatterShader.bindTexture(9, "normalMap", ctx.gBufferNormalTex.id());
    glBindSampler(8, 0);
    glBindSampler(9, 0);
    scatterShader.setUniform("lightPosObj", lightPosObj);
    scatterShader.setUniform("rayBias", rayBias);
    scatterShader.setUniform("windowWidth", ctx.windowWidth);
    scatterShader.setUniform("windowHeight", ctx.windowHeight);
    scatterShader.setUniform("gridSize", gridSize);
    setUintUniform(scatterShader, "maxSamples", maxSamples);
    glDispatchCompute(screenGroupsX, screenGroupsY, 1u);

    // 8. Prepare, near-clip, frustum-cull, and precompute normalized edge planes for all scene triangles.
    if (numTriangles > 0u) {
        prepareTrisShader.use();
        prepareTrisShader.setUniform("lightViewModel", lightViewModel);
        prepareTrisShader.setUniform("lightPosObj", lightPosObj);
        setUintUniform(prepareTrisShader, "numTriangles", numTriangles);
        setUintUniform(prepareTrisShader, "maxPreparedTris", maxPreparedTris);
        prepareTrisShader.setUniform("gridSize", gridSize);
        const GLuint triGroups = (numTriangles + 255u) / 256u;
        glDispatchCompute(triGroups, 1u, 1u);
    }

    // 9. Fill hardware depth buffer with per-cell max light-space depth (0.0 for empty cells -> free Early-Z skip).
    glBindFramebuffer(GL_FRAMEBUFFER, izbDepthFBO);
    glViewport(0, 0, gridSize, gridSize);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glDepthMask(GL_TRUE);

    fillDepthShader.use();
    fillDepthShader.setUniform("gridSize", gridSize);
    ctx.fullscreenQuad.draw();

    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);

    // 10. Conservative light-space rasterization with exact 3D frustum-traced triangle-sample intersection.
    if (numTriangles > 0u) {
        glDepthFunc(GL_LEQUAL);
        glDepthMask(GL_FALSE);
        if (hasNvConservativeRaster) {
            glEnable(kGlConservativeRasterizationNv);
        }

        rasterShader.use();
        rasterShader.setUniform("gridSize", gridSize);
        setUintUniform(rasterShader, "maxSamples", maxSamples);
        rasterShader.setUniform("rayBiasSq", rayBias * rayBias);
        rasterShader.setUniform("lightPosObj", lightPosObj);

        glBindVertexArray(emptyVao);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, afsmParamsBuf);
        glDrawArraysIndirect(GL_TRIANGLES, reinterpret_cast<const void *>(kDrawCountOffsetBytes));
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
        glBindVertexArray(0);

        if (hasNvConservativeRaster) {
            glDisable(kGlConservativeRasterizationNv);
        }
    }

    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    endShadowPrepGpuTiming();

    // 11. Deferred Phong shading directly from the exact visibility bitmask SSBO and G-Buffer.
    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);

    resolveShader.use();
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, visibilityBitsBuf);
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
    ctx.fullscreenQuad.draw();

    ShaderProgram::unbind();
}

void AFSMPipeline::cleanup() noexcept {
    if (!initialized) {
        return;
    }

    boundsShader.reset();
    finalizeFrustumShader.reset();
    countCellsShader.reset();
    scanBlockShader.reset();
    scanAddShader.reset();
    scatterShader.reset();
    fillDepthShader.reset();
    prepareTrisShader.reset();
    rasterShader.reset();
    resolveShader.reset();

    deleteBuffer(afsmParamsBuf);
    deleteBuffer(visibilityBitsBuf);
    deleteBuffer(cellCountBuf);
    deleteBuffer(cellOffsetBuf);
    deleteBuffer(cellWriteCursorBuf);
    deleteBuffer(cellMaxZBitsBuf);
    deleteBuffer(scanBlockSums1Buf);
    deleteBuffer(scanBlockOffsets1Buf);
    deleteBuffer(scanBlockSums2Buf);
    deleteBuffer(scanBlockOffsets2Buf);
    deleteBuffer(samplesBuf);
    deleteBuffer(scenePositionsBuf);
    deleteBuffer(sceneIndicesBuf);
    deleteBuffer(preparedTrisBuf);

    deleteFramebuffer(izbDepthFBO);
    deleteTexture(izbDepthTex);
    deleteVao(emptyVao);

    cachedWidth = 0;
    cachedHeight = 0;
    gridSize = 0;
    gridCells = 0u;
    maxSamples = 0u;
    visibilityWordCount = 0u;
    l0Groups = 0u;
    l1Groups = 0u;
    numTriangles = 0u;
    maxPreparedTris = 0u;
    hasNvConservativeRaster = false;
    initialized = false;
}
