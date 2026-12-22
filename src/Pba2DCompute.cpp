#include "Pba2DCompute.h"

#include <array>
#include <utility>

namespace {

constexpr int kBlockSize = 64;
constexpr int kDefaultFloodBand = 16;
constexpr int kDefaultMaurerBand = 16;
constexpr int kDefaultColorBand = 16;

GLuint ceilDiv(int value, int divisor) noexcept {
    return static_cast<GLuint>((value + divisor - 1) / divisor);
}

} // namespace

Pba2DCompute::~Pba2DCompute() {
    reset();
}

void Pba2DCompute::ensureInitialized(int width, int height) {
    if (initialized && origWidth == width && origHeight == height) {
        return;
    }
    reset();

    origWidth = width;
    origHeight = height;
    paddedWidth = ((width + kBlockSize - 1) / kBlockSize) * kBlockSize;
    paddedHeight = ((height + kBlockSize - 1) / kBlockSize) * kBlockSize;

    const auto byteSize =
        static_cast<GLsizeiptr>(static_cast<size_t>(paddedWidth) * static_cast<size_t>(paddedHeight) * sizeof(int));

    std::array<GLuint, 3> buffers{};
    glCreateBuffers(static_cast<GLsizei>(buffers.size()), buffers.data());
    for (GLuint buf : buffers) {
        glNamedBufferStorage(buf, byteSize, nullptr, 0);
    }
    buf0 = buffers[0];
    buf1 = buffers[1];
    bufTransposed = buffers[2];

    edtOutputTex.createRGBA32F(origWidth, origHeight, GL_NEAREST, false);

    initHardShadowShader = ShaderProgram::loadCompute("Shaders/EDT/InitHardShadow.comp");
    initSoftShadowShader = ShaderProgram::loadCompute("Shaders/EDT/InitSoftShadow.comp");
    floodDownShader = ShaderProgram::loadCompute("Shaders/EDT/FloodDown.comp");
    floodUpShader = ShaderProgram::loadCompute("Shaders/EDT/FloodUp.comp");
    propagateInterbandShader = ShaderProgram::loadCompute("Shaders/EDT/PropagateInterband.comp");
    updateVerticalShader = ShaderProgram::loadCompute("Shaders/EDT/UpdateVertical.comp");
    transposeShader = ShaderProgram::loadCompute("Shaders/EDT/Transpose.comp");
    proximatePointsShader = ShaderProgram::loadCompute("Shaders/EDT/ProximatePoints.comp");
    createForwardPointersShader = ShaderProgram::loadCompute("Shaders/EDT/CreateForwardPointers.comp");
    mergeBandsShader = ShaderProgram::loadCompute("Shaders/EDT/MergeBands.comp");
    doubleToSingleListShader = ShaderProgram::loadCompute("Shaders/EDT/DoubleToSingleList.comp");
    colorShader = ShaderProgram::loadCompute("Shaders/EDT/Color.comp");
    normalizeHardShadowShader = ShaderProgram::loadCompute("Shaders/EDT/NormalizeHardShadowEDT.comp");
    softShadowEdtShader = ShaderProgram::loadCompute("Shaders/EDT/SoftShadowEDT.comp");

    initialized = true;
}

void Pba2DCompute::runTranspose(GLuint srcSsbo, GLuint dstSsbo, int srcWidth, int srcHeight) {
    transposeShader.use();
    transposeShader.setUniform("srcWidth", srcWidth);
    transposeShader.setUniform("srcHeight", srcHeight);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, srcSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, dstSsbo);
    glDispatchCompute(static_cast<GLuint>(srcWidth / 32), static_cast<GLuint>(srcHeight / 32), 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

void Pba2DCompute::runPba2D(int floodBand, int maurerBand, int colorBand) {
    const auto groupsW = static_cast<GLuint>(paddedWidth / kBlockSize);
    const auto groupsH = static_cast<GLuint>(paddedHeight / kBlockSize);

    // Phase 1: Vertical sweep
    floodDownShader.use();
    floodDownShader.setUniform("width", paddedWidth);
    floodDownShader.setUniform("bandSize", paddedHeight / floodBand);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buf1);
    glDispatchCompute(groupsW, static_cast<GLuint>(floodBand), 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    floodUpShader.use();
    floodUpShader.setUniform("width", paddedWidth);
    floodUpShader.setUniform("bandSize", paddedHeight / floodBand);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf1);
    glDispatchCompute(groupsW, static_cast<GLuint>(floodBand), 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    propagateInterbandShader.use();
    propagateInterbandShader.setUniform("width", paddedWidth);
    propagateInterbandShader.setUniform("height", paddedHeight);
    propagateInterbandShader.setUniform("bandSize", paddedHeight / floodBand);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf1);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buf0);
    glDispatchCompute(groupsW, static_cast<GLuint>(floodBand), 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    updateVerticalShader.use();
    updateVerticalShader.setUniform("width", paddedWidth);
    updateVerticalShader.setUniform("bandSize", paddedHeight / floodBand);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buf1);
    glDispatchCompute(groupsW, static_cast<GLuint>(floodBand), 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // Transpose (paddedW x paddedH -> paddedH x paddedW)
    runTranspose(buf1, bufTransposed, paddedWidth, paddedHeight);

    // Phase 2: Horizontal Maurer coloring (operating on transposed layout: width=paddedHeight, height=paddedWidth)
    proximatePointsShader.use();
    proximatePointsShader.setUniform("width", paddedHeight);
    proximatePointsShader.setUniform("bandSize", paddedWidth / maurerBand);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufTransposed);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buf0);
    glDispatchCompute(groupsH, static_cast<GLuint>(maurerBand), 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    createForwardPointersShader.use();
    createForwardPointersShader.setUniform("width", paddedHeight);
    createForwardPointersShader.setUniform("bandSize", paddedWidth / maurerBand);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf0);
    glDispatchCompute(groupsH, static_cast<GLuint>(maurerBand), 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    mergeBandsShader.use();
    mergeBandsShader.setUniform("width", paddedHeight);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufTransposed);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buf0);
    for (int noBand = maurerBand; noBand > 1; noBand /= 2) {
        mergeBandsShader.setUniform("bandSize", paddedWidth / noBand);
        glDispatchCompute(groupsH, static_cast<GLuint>(noBand / 2), 1u);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    doubleToSingleListShader.use();
    doubleToSingleListShader.setUniform("width", paddedHeight);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufTransposed);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buf0);
    glDispatchCompute(groupsH, static_cast<GLuint>(paddedWidth), 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // Phase 3: Color rows (m3 = colorBand = 16, local_size = 4x16)
    (void)colorBand;
    colorShader.use();
    colorShader.setUniform("width", paddedHeight);
    colorShader.setUniform("height", paddedWidth);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bufTransposed);
    glDispatchCompute(static_cast<GLuint>(paddedHeight / 4), 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // Transpose back (paddedH x paddedW -> paddedW x paddedH)
    runTranspose(bufTransposed, buf1, paddedHeight, paddedWidth);
}

void Pba2DCompute::computeHardShadowEDT(GLuint hardShadowTex, GLuint positionTex, float penumbraSize,
                                        float shadowIntensity, float zNear, float zFar) {
    initHardShadowShader.use();
    initHardShadowShader.setUniform("origWidth", origWidth);
    initHardShadowShader.setUniform("origHeight", origHeight);
    initHardShadowShader.setUniform("paddedWidth", paddedWidth);
    initHardShadowShader.setUniform("paddedHeight", paddedHeight);
    initHardShadowShader.setUniform("zNear", zNear);
    initHardShadowShader.setUniform("zFar", zFar);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf0);
    glBindTextureUnit(0, hardShadowTex);
    glDispatchCompute(ceilDiv(paddedWidth, 16), ceilDiv(paddedHeight, 16), 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    runPba2D(kDefaultFloodBand, kDefaultMaurerBand, kDefaultColorBand);

    normalizeHardShadowShader.use();
    normalizeHardShadowShader.setUniform("origWidth", origWidth);
    normalizeHardShadowShader.setUniform("origHeight", origHeight);
    normalizeHardShadowShader.setUniform("paddedWidth", paddedWidth);
    normalizeHardShadowShader.setUniform("penumbraSize", penumbraSize);
    normalizeHardShadowShader.setUniform("shadowIntensity", shadowIntensity);
    normalizeHardShadowShader.setUniform("zNear", zNear);
    normalizeHardShadowShader.setUniform("zFar", zFar);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf1);
    glBindTextureUnit(0, hardShadowTex);
    glBindTextureUnit(1, positionTex);
    glBindImageTexture(0, edtOutputTex.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
    glDispatchCompute(ceilDiv(origWidth, 16), ceilDiv(origHeight, 16), 1u);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    ShaderProgram::unbind();
}

void Pba2DCompute::computeSoftShadowEDT(GLuint inputTex, GLuint positionTex, float shadowIntensity, float zNear,
                                        float zFar) {
    initSoftShadowShader.use();
    initSoftShadowShader.setUniform("origWidth", origWidth);
    initSoftShadowShader.setUniform("origHeight", origHeight);
    initSoftShadowShader.setUniform("paddedWidth", paddedWidth);
    initSoftShadowShader.setUniform("paddedHeight", paddedHeight);
    initSoftShadowShader.setUniform("siteValue", 0.0f);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf0);
    glBindTextureUnit(0, inputTex);
    glDispatchCompute(ceilDiv(paddedWidth, 16), ceilDiv(paddedHeight, 16), 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    runPba2D(kDefaultFloodBand, kDefaultMaurerBand, kDefaultColorBand);

    softShadowEdtShader.use();
    softShadowEdtShader.setUniform("origWidth", origWidth);
    softShadowEdtShader.setUniform("origHeight", origHeight);
    softShadowEdtShader.setUniform("paddedWidth", paddedWidth);
    softShadowEdtShader.setUniform("shadowIntensity", shadowIntensity);
    softShadowEdtShader.setUniform("zNear", zNear);
    softShadowEdtShader.setUniform("zFar", zFar);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf1);
    glBindTextureUnit(0, inputTex);
    glBindTextureUnit(1, positionTex);
    glBindImageTexture(0, edtOutputTex.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
    glDispatchCompute(ceilDiv(origWidth, 16), ceilDiv(origHeight, 16), 1u);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    ShaderProgram::unbind();
}

void Pba2DCompute::reset() noexcept {
    if (!std::exchange(initialized, false)) {
        return;
    }

    initHardShadowShader.reset();
    initSoftShadowShader.reset();
    floodDownShader.reset();
    floodUpShader.reset();
    propagateInterbandShader.reset();
    updateVerticalShader.reset();
    transposeShader.reset();
    proximatePointsShader.reset();
    createForwardPointersShader.reset();
    mergeBandsShader.reset();
    doubleToSingleListShader.reset();
    colorShader.reset();
    normalizeHardShadowShader.reset();
    softShadowEdtShader.reset();

    edtOutputTex.reset();

    const std::array<GLuint, 3> buffers{buf0, buf1, bufTransposed};
    glDeleteBuffers(static_cast<GLsizei>(buffers.size()), buffers.data());
    buf0 = 0;
    buf1 = 0;
    bufTransposed = 0;
    origWidth = 0;
    origHeight = 0;
    paddedWidth = 0;
    paddedHeight = 0;
}
