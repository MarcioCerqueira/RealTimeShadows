#include "SoftShadowRenderer.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <numbers>
#include <ranges>
#include <utility>
#include <glm/gtc/matrix_transform.hpp>
#include "AppUtils.h"

namespace {

constexpr int kUniformSampleCount = 289; // 17x17

constexpr int powerOfTwo(int exponent) noexcept {
    if (exponent <= 0) {
        return 1;
    }
    return 1 << exponent;
}

constexpr int floorLog2(int value) noexcept {
    return value > 1 ? static_cast<int>(std::bit_width(static_cast<unsigned int>(value))) - 1 : 0;
}

GLuint ceilDiv(int value, int divisor) noexcept {
    return static_cast<GLuint>((value + divisor - 1) / divisor);
}

constexpr int computeEvaluationDivisor(int level, bool revectorized, bool rpcf, bool lowerAccuracy) noexcept {
    if (revectorized) {
        if (level <= 1) {
            return 1;
        }
        if (level <= 3) {
            return rpcf ? 3 : 2;
        }
        return rpcf ? 6 : 4;
    }
    return lowerAccuracy ? 4 : 1;
}

std::vector<float> buildBilateralSpatialKernel(int order, float sigmaSpace) {
    if (order <= 0) {
        return {};
    }

    std::vector<float> kernel(static_cast<size_t>(order), 0.0f);
    const int kernelCenter = order / 2;
    constexpr float kInvSqrt2Pi = std::numbers::inv_sqrtpi_v<float> / std::numbers::sqrt2_v<float>;
    for (int i = 0; i <= kernelCenter; i++) {
        const float value =
            kInvSqrt2Pi * std::exp((-0.5f * static_cast<float>(i * i)) / (sigmaSpace * sigmaSpace)) / sigmaSpace;
        kernel[static_cast<size_t>(kernelCenter - i)] = value;
        if (kernelCenter + i < order) {
            kernel[static_cast<size_t>(kernelCenter) + static_cast<size_t>(i)] = value;
        }
    }
    return kernel;
}

struct TangentBasis {
    glm::vec3 right;
    glm::vec3 up;
};

TangentBasis computeLightTangentBasis(const Light &base) {
    const glm::vec3 diff = base.at - base.eye;
    const float lenSq = glm::dot(diff, diff);
    if (lenSq < 1e-8f) {
        return {.right = {1.0f, 0.0f, 0.0f}, .up = {0.0f, 1.0f, 0.0f}};
    }
    const glm::vec3 forward = diff / std::sqrt(lenSq);
    glm::vec3 right = glm::cross(forward, base.up);
    if (glm::dot(right, right) < 1e-6f) {
        right = glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f));
    }
    right = glm::normalize(right);
    const glm::vec3 orthoUp = glm::normalize(glm::cross(right, forward));
    return {.right = right, .up = orthoUp};
}

glm::vec3 sampleUniformGrid(const Light &base, const TangentBasis &basis, glm::vec3 sample, int numberOfPointLights,
                            int sampleIndex) {
    const float halfSize = static_cast<float>(base.size) / 2.0f;
    const float factor = std::sqrt(static_cast<float>(numberOfPointLights));
    const float sampleSize = (factor - 1.0f) / 2.0f;
    const int factorInt = static_cast<int>(factor);
    const int col = sampleIndex % factorInt;
    const int row = sampleIndex / factorInt;

    const float dx = ((static_cast<float>(col) - sampleSize) / sampleSize) * halfSize;
    const float dy = ((static_cast<float>(row) - sampleSize) / sampleSize) * halfSize;
    return sample + dx * basis.right + dy * basis.up;
}

} // namespace

void SoftShadowRenderer::ensureLightCreated(const AppContext &ctx) {
    if (lightInitialized) {
        return;
    }

    light = Light{
        .eye = glm::vec3(0.0f),
        .at = ctx.sceneLoader->getLightAt(),
        .up = glm::vec3(0.0f, 0.0f, 1.0f),
        .size = 16,
    };
    areaLightBase = light;
    quadTreeLightSource.emplace(light);
    lightInitialized = true;
}

void SoftShadowRenderer::ensureSatBuffers() {
    if (satSsbo != 0 && satTempSsbo != 0) {
        return;
    }
    const auto byteSize = static_cast<GLsizeiptr>(static_cast<size_t>(shadowMapWidth) *
                                                  static_cast<size_t>(shadowMapHeight) * sizeof(glm::dvec4));
    std::array<GLuint, 2> buffers{};
    glCreateBuffers(static_cast<GLsizei>(buffers.size()), buffers.data());
    for (GLuint buf : buffers) {
        glNamedBufferStorage(buf, byteSize, nullptr, 0);
    }
    satTempSsbo = buffers[0];
    satSsbo = buffers[1];
}

void SoftShadowRenderer::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    ensureLightCreated(ctx);
    glCreateQueries(GL_ANY_SAMPLES_PASSED, static_cast<GLsizei>(queryObjects.size()), queryObjects.data());

    bilateralSigmaColor = 1.0f;
    bilateralSigmaSpace = 0.001f;
    bilateralKernel = buildBilateralSpatialKernel(ctx.shadowParams.kernelSize > 0 ? ctx.shadowParams.kernelSize : 15,
                                                  bilateralSigmaSpace);

    // 289-layer texture arrays for accurate soft shadows are allocated lazily on first use.
    shadowMapColor.createRGBA32F(shadowMapWidth, shadowMapHeight, GL_LINEAR_MIPMAP_LINEAR);
    tempShadowMapColor.createRGBA32F(shadowMapWidth, shadowMapHeight, GL_LINEAR);
    satShadowMapColor.createRGBA32F(shadowMapWidth, shadowMapHeight, GL_LINEAR);
    hierarchicalShadowMapColor.createRGBA32F(shadowMapWidth, shadowMapHeight, GL_NEAREST_MIPMAP_NEAREST, true);
    softShadowMapColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_LINEAR);
    hardShadowMapColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    partialBlockerColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    quadTreeReprojColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    tempVisibilityColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    visibilityColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    edtInputColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    edtPositionColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);

    shadowMapDepth.createDepth32F(shadowMapWidth, shadowMapHeight);
    tempShadowMapDepth.createDepth32F(shadowMapWidth, shadowMapHeight);

    shadowFBO.create(shadowMapDepth.id(), {shadowMapColor.id()});
    tempShadowFBO.create(tempShadowMapDepth.id(), {tempShadowMapColor.id()});
    softShadowFBO.create(0, {softShadowMapColor.id()});
    hardShadowFBO.create(0, {hardShadowMapColor.id()});
    partialBlockerFBO.create(0, {partialBlockerColor.id()});
    quadTreeReprojFBO.create(0, {quadTreeReprojColor.id(), tempVisibilityColor.id()});
    edtFBO.create(0, {edtInputColor.id(), edtPositionColor.id()});

    hardShadowShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/HardShadow/HardShadow.frag");
    rsmssShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/HardShadow/FilteredRBSM.frag");
    smsrShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/HardShadow/NonConservativeRBSM.frag");
    discontinuityShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/HardShadow/Discontinuity.frag");
    exponentialShader = ShaderProgram::loadShadowMap("Shaders/SoftShadow/Exponential.frag");
    momentShader = ShaderProgram::loadShadowMap("Shaders/SoftShadow/Moments/Moments.frag");
    satRowScanShader = ShaderProgram::loadCompute("Shaders/SoftShadow/Moments/SATRowScan.comp");
    satTransposeShader = ShaderProgram::loadCompute("Shaders/SoftShadow/Moments/SATTranspose.comp");
    prepareMinMaxShader = ShaderProgram::loadCompute("Shaders/SoftShadow/Moments/PrepareMinMax.comp");
    minMaxDownsampleShader = ShaderProgram::loadCompute("Shaders/SoftShadow/Moments/MinMaxDownsample.comp");
    partialBlockerSearchShader =
        ShaderProgram::loadFullscreen("Shaders/SoftShadow/ScreenSpace/PartialAverageBlockerDepth.frag");
    partialShadowFilteringShader =
        ShaderProgram::loadFullscreen("Shaders/SoftShadow/ScreenSpace/PartialShadowFiltering.frag");
    screenSpacePenumbraSizeEstimationShader =
        ShaderProgram::loadFullscreen("Shaders/SoftShadow/ScreenSpace/ScreenSpacePenumbraSizeEstimation.frag");
    screenSpaceSoftShadowShader =
        ShaderProgram::loadFullscreen("Shaders/SoftShadow/ScreenSpace/ScreenSpaceSoftShadow.frag");
    meanFilterShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/ScreenSpace/MeanFilter.frag");
    edgeFilterShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/ScreenSpace/EdgeFilter.frag");
    quadTreeReprojectionShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/QuadTree/Reprojection.frag");
    quadTreeEvaluationShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/QuadTree/Evaluation.frag");
    revectorizationBasedQuadTreeReprojectionShader =
        ShaderProgram::loadFullscreen("Shaders/SoftShadow/QuadTree/RevectorizationBasedReprojection.frag");
    plausibleSoftShadowShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/SoftShadow/PlausibleSoftShadow.frag");
    rbssmShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/SoftShadow/RBSSM.frag");
    accurateSoftShadowShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/SoftShadow/AccurateSoftShadow.frag");
    revectorizationBasedAccurateSoftShadowShader =
        ShaderProgram::loadFullscreen("Shaders/SoftShadow/SoftShadow/RevectorizationBasedAccurateSoftShadow.frag");

    initialized = true;
}

void SoftShadowRenderer::ensureAccurateSoftShadowResources(const AppContext &ctx, bool needDiscontinuityArray) {
    if (!depthShadowMapArray) {
        depthShadowMapArray.createDepth32F(shadowMapWidth, shadowMapHeight, kUniformSampleCount);
        layeredShadowFBO.createLayeredDepthOnly(depthShadowMapArray.id(), false);

        glCreateBuffers(1, &lightMvpSsbo);
        glNamedBufferStorage(lightMvpSsbo, static_cast<GLsizeiptr>(kUniformSampleCount * sizeof(glm::mat4)), nullptr,
                             GL_DYNAMIC_STORAGE_BIT);

        if (GLEW_ARB_shader_viewport_layer_array) {
            layeredShadowMapShader =
                ShaderProgram::load("Shaders/Common/LayeredShadowMapFast.vert", "Shaders/Common/EmptyDepth.frag");
        } else {
            layeredShadowMapShader =
                ShaderProgram::load("Shaders/Common/LayeredShadowMap.vert", "Shaders/Common/LayeredShadowMap.geom",
                                    "Shaders/Common/EmptyDepth.frag");
        }
    }
    if (needDiscontinuityArray && !discontinuityMapArray) {
        discontinuityMapArray.createRGBA8(ctx.windowWidth, ctx.windowHeight, kUniformSampleCount);
    }
}

void SoftShadowRenderer::selectTechnique(AppContext &ctx, TechniqueId technique) {
    ensureLightCreated(ctx);
    ctx.resetAllShadowParams(technique);

    ShadowParams &params = ctx.shadowParams;
    params.useSAT = false;
    params.shadowMapWidth = shadowMapWidth;
    params.shadowMapHeight = shadowMapHeight;
    params.windowWidth = ctx.windowWidth;
    params.windowHeight = ctx.windowHeight;
    params.shadowIntensity = ctx.shadowIntensity;
    params.blockerSearchSize = ctx.blockerSearchSize;
    params.kernelSize = 7;
    params.lightSourceRadius = light.size / 2;
    params.blockerThreshold = 0.0075f;
    params.filterThreshold = 1.0f;
    params.maxSearch = 16;
    params.depthThreshold = ctx.sceneLoader->getDepthThreshold();
    params.HSMAlpha = ctx.sceneLoader->getHSMAlpha();
    params.HSMBeta = ctx.sceneLoader->getHSMBeta();
    firstFrame = true;

    using enum TechniqueId;
    switch (technique) {
    case PCSS:
        params.kernelSize = 15;
        break;
    case SAVSM:
    case ESSM:
    case MSSM:
        params.useSAT = true;
        break;
    case VSSM:
        params.useSAT = true;
        params.useHierarchicalShadowMap = true;
        break;
    case RBSSM:
        params.useHierarchicalShadowMap = true;
        params.kernelSize = 7;
        break;
    case EDTSSM:
        params.kernelSize = 15;
        break;
    case SSABSS:
        params.kernelSize = 23;
        break;
    case SSRBSSM:
        params.useHierarchicalShadowMap = true;
        params.kernelSize = 23;
        break;
    case MonteCarlo:
        params.numberOfSamples = kUniformSampleCount;
        std::ranges::fill_n(params.accFactor.begin(), params.numberOfSamples, 1.0f);
        break;
    case RBAdaptiveSampling:
        params.adaptiveSamplingLowerAccuracy = true;
        params.useRPCF = false;
        break;
    default:
        break;
    }
}

void SoftShadowRenderer::updateLight(const AppContext &ctx) {
    glm::vec3 baseLightEye = ctx.sceneLoader->getLightPosition() + ctx.lightTranslationVector;
    if (ctx.animationOn) {
        const glm::mat4 rot =
            glm::rotate(glm::mat4(1.0f), glm::radians(ctx.animation / 10.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        baseLightEye = glm::mat3(rot) * baseLightEye;
    }

    light.eye = baseLightEye;
    areaLightBase.eye = baseLightEye;
    if (quadTreeLightSource) {
        quadTreeLightSource->setEye(baseLightEye);
    }
}

void SoftShadowRenderer::displaySceneFromLightPOV(AppContext &ctx) {
    const ShadowParams &params = ctx.shadowParams;
    if (params.technique != TechniqueId::MonteCarlo && !params.isAdaptiveSampling()) {
        updateLight(ctx);
    }

    const ShaderProgram *shader = &ctx.commonSceneShader;
    if (params.technique == TechniqueId::SAVSM || params.technique == TechniqueId::VSSM ||
        params.technique == TechniqueId::MSSM) {
        shader = &momentShader;
    } else if (params.technique == TechniqueId::ESSM) {
        shader = &exponentialShader;
    }

    ctx.renderSceneFromLightPOV(*shader, light.eye, light.at, light.up, shadowMapWidth, shadowMapHeight, lightMVP);
}

void SoftShadowRenderer::displaySceneFromGBuffer(AppContext &ctx, const ShaderProgram &shader) {
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClear(GL_COLOR_BUFFER_BIT);

    ShadowParams &params = ctx.shadowParams;
    if (!params.isAdaptiveSampling() || adaptiveSamplingFinalRendering) {
        updateLight(ctx);
    }

    shader.use();
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);

    params.shadowMap = shadowMapDepth.id();
    params.shadowMapDepth = shadowMapDepth.id();
    params.softShadowMap = softShadowMapColor.id();
    params.lightMVP = lightMVP;
    if (params.useHardShadowMap) {
        params.hardShadowMap = hardShadowMapColor.id();
    }
    if (params.usePartialAverageBlockerDepthMap) {
        params.hardShadowMap = partialBlockerColor.id();
    }
    if (params.useHierarchicalShadowMap) {
        params.hierarchicalShadowMap = hierarchicalShadowMapColor.id();
    }
    if (params.isSoftMomentOrExp()) {
        params.SATShadowMap = shadowMapColor.id();
        if (params.useSAT && satSsbo != 0) {
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, satSsbo);
        }
    }
    if (params.technique == TechniqueId::SSPCSS || params.technique == TechniqueId::SSABSS ||
        params.technique == TechniqueId::SSSM || params.technique == TechniqueId::SSRBSSM) {
        ctx.configureSeparableFilterUniforms(shader, bilateralKernel, false, false, bilateralSigmaSpace,
                                             bilateralSigmaColor);
    }
    if (params.technique == TechniqueId::MonteCarlo || params.isAdaptiveSampling()) {
        params.shadowMapArray = depthShadowMapArray.id();
    }
    if (params.technique == TechniqueId::RBAdaptiveSampling) {
        params.discontinuityMapArray = discontinuityMapArray.id();
        params.visibilityMap = visibilityColor.id();
    }

    params.renderFromCamera = false;
    params.renderFromGBuffer = true;

    ctx.configureShadowUniforms(shader);
    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    ctx.configurePhongUniforms(shader, proj, view, model, light.eye, true);
    ctx.fullscreenQuad.draw();
    ShaderProgram::unbind();
}

std::array<int, 4> SoftShadowRenderer::computeChildIndices(int level, int nodeIndex) const noexcept {
    const int div = powerOfTwo(level);
    const int x = nodeIndex % div;
    const int y = nodeIndex / div;
    const int baseIndex = 2 * x + powerOfTwo(level + 2) * y;
    const int rowStride = powerOfTwo(level + 1);
    return {baseIndex, baseIndex + 1, baseIndex + rowStride, baseIndex + rowStride + 1};
}

void SoftShadowRenderer::renderBatchShadowMaps(AppContext &ctx, const std::vector<glm::mat4> &batchMvps,
                                               int baseLayer) {
    if (batchMvps.empty()) {
        return;
    }
    glNamedBufferSubData(lightMvpSsbo, static_cast<GLintptr>(static_cast<size_t>(baseLayer) * sizeof(glm::mat4)),
                         static_cast<GLsizeiptr>(batchMvps.size() * sizeof(glm::mat4)), batchMvps.data());

    layeredShadowFBO.bind();
    glViewport(0, 0, shadowMapWidth, shadowMapHeight);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(4.0f, 20.0f);
    glDisable(GL_BLEND);
    layeredShadowMapShader.use();
    layeredShadowMapShader.setUniform("baseLayer", baseLayer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, lightMvpSsbo);
    ctx.sceneBuffers.drawInstanced(static_cast<GLsizei>(batchMvps.size()));
    ShaderProgram::unbind();
    glDisable(GL_POLYGON_OFFSET_FILL);
    Framebuffer::unbind();
}

void SoftShadowRenderer::evaluateAreaLightSourceBFS(AppContext &ctx, QuadTreeLightSource &root) {
    ShadowParams &params = ctx.shadowParams;
    const bool isRBAdaptive = (params.technique == TechniqueId::RBAdaptiveSampling);
    const float aspect = static_cast<float>(shadowMapWidth) / static_cast<float>(shadowMapHeight);
    const glm::mat4 proj = glm::perspective(glm::radians(ctx.fov), aspect, ctx.zNear, ctx.zFar);
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));

    struct ActiveNode {
        QuadTreeLightSource *node;
        int nodeIndex;
        std::array<int, 4> cornerLayers{};
    };

    std::vector<ActiveNode> currentLevel;
    currentLevel.push_back({.node = &root, .nodeIndex = 0});

    for (int level = 0; level < maxLevel && !currentLevel.empty(); level++) {
        const int childFactor = 16 / powerOfTwo(level);
        const int parentFactor = powerOfTwo(level);
        const int baseLayer = quadTreeShadowMapSamples;

        std::vector<glm::mat4> batchMvps;
        std::vector<int> batchLayers;

        // 1. Collect all unique unrendered corner shadow maps for this level.
        for (auto &entry : currentLevel) {
            for (int corner = 0; corner < 4; corner++) {
                const int ix = (corner % 2) * childFactor + (entry.nodeIndex % parentFactor) * childFactor;
                const int iy = (corner / 2) * childFactor + (entry.nodeIndex / parentFactor) * childFactor;
                const auto x = static_cast<size_t>(ix);
                const auto y = static_cast<size_t>(iy);

                if (quadTreeShadowMapIndices[x][y]) {
                    entry.cornerLayers[static_cast<size_t>(corner)] = quadTreeHash[x][y];
                    continue;
                }
                if (quadTreeShadowMapSamples >= kUniformSampleCount) {
                    entry.cornerLayers[static_cast<size_t>(corner)] = 0;
                    continue;
                }

                quadTreeShadowMapIndices[x][y] = true;
                const int layer = quadTreeShadowMapSamples++;
                quadTreeHash[x][y] = layer;
                entry.cornerLayers[static_cast<size_t>(corner)] = layer;

                const glm::vec3 sampleEye = entry.node->getEye(corner);
                const glm::vec3 sampleAt = entry.node->getAt(corner);
                const glm::mat4 view = glm::lookAt(sampleEye, sampleAt, light.up);
                const glm::mat4 mvp = proj * view * model;

                params.lightMVPs[static_cast<size_t>(layer)] = mvp;
                batchMvps.push_back(mvp);
                batchLayers.push_back(layer);
            }
        }

        // 2. Render all new shadow maps for this level in ONE instanced draw call.
        renderBatchShadowMaps(ctx, batchMvps, baseLayer);

        // 3. For RBAdaptiveSampling, compute discontinuity maps for newly created samples.
        if (isRBAdaptive) {
            const bool prevQuadTreeEval = std::exchange(params.quadTreeEvaluation, false);
            params.revectorizationQuadTreeEvaluation = false;
            for (const int layer : batchLayers) {
                lightMVP = params.lightMVPs[static_cast<size_t>(layer)];
                params.currentShadowMapSample = layer;
                hardShadowFBO.bind();
                hardShadowFBO.attachColorLayer(discontinuityMapArray.id(), layer);
                glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
                displaySceneFromGBuffer(ctx, discontinuityShader);
                Framebuffer::unbind();
            }
            params.quadTreeEvaluation = prevQuadTreeEval;
        }

        // 4. Issue reprojection + occlusion queries for every active node at this level without syncing per node.
        const size_t queryCount = std::min(currentLevel.size(), kMaxLevelQueries);
        const int div =
            computeEvaluationDivisor(level, isRBAdaptive, params.useRPCF, params.adaptiveSamplingLowerAccuracy);
        for (size_t i = 0uz; i < queryCount; i++) {
            const auto &entry = currentLevel[i];
            params.localQuadTreeHash = entry.cornerLayers;
            light.eye = entry.node->getEye();
            light.at = entry.node->getAt();

            if (isRBAdaptive) {
                params.revectorizationQuadTreeEvaluation = true;
                params.quadTreeLevel = level;
            }

            glDisable(GL_CULL_FACE);
            glDisable(GL_POLYGON_OFFSET_FILL);
            glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
            quadTreeReprojFBO.bind();
            if (params.revectorizationQuadTreeEvaluation) {
                displaySceneFromGBuffer(ctx, revectorizationBasedQuadTreeReprojectionShader);
            } else {
                displaySceneFromGBuffer(ctx, quadTreeReprojectionShader);
            }
            Framebuffer::unbind();

            if (isRBAdaptive) {
                glCopyImageSubData(tempVisibilityColor.id(), GL_TEXTURE_2D, 0, 0, 0, 0, visibilityColor.id(),
                                   GL_TEXTURE_2D, 0, 0, 0, 0, ctx.windowWidth, ctx.windowHeight, 1);
                params.revectorizationQuadTreeEvaluation = false;
            }

            glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
            glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
            glBeginQuery(GL_ANY_SAMPLES_PASSED, queryObjects[i]);
            glViewport(0, 0, ctx.windowWidth / div, ctx.windowHeight / div);
            ctx.fullscreenQuad.drawTexture(quadTreeEvaluationShader, quadTreeReprojColor.id(), ctx.windowWidth / div,
                                           ctx.windowHeight / div);
            glEndQuery(GL_ANY_SAMPLES_PASSED);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            Framebuffer::unbind();
        }

        // 5. Read all query results for this level (single GPU sync per level!).
        std::vector<ActiveNode> nextLevel;
        for (size_t i = 0uz; i < queryCount; i++) {
            GLuint anyPassed = 0;
            glGetQueryObjectuiv(queryObjects[i], GL_QUERY_RESULT, &anyPassed);
            auto &entry = currentLevel[i];

            if (anyPassed != 0) {
                if (!entry.node->hasAnyChildren()) {
                    entry.node->subdivide();
                }
                const std::array<int, 4> childIndices = computeChildIndices(level, entry.nodeIndex);
                for (int c = 0; c < 4; c++) {
                    nextLevel.push_back(
                        {.node = entry.node->getChildNode(c), .nodeIndex = childIndices[static_cast<size_t>(c)]});
                }
            } else if (isRBAdaptive && temporalCoherency && entry.node->hasAnyChildren()) {
                entry.node->condense();
            }
        }

        currentLevel = std::move(nextLevel);
    }
}

void SoftShadowRenderer::renderSubAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex) {
    ShadowParams &params = ctx.shadowParams;
    const int level = quadTree.getLevel();
    const int childFactor = 16 / powerOfTwo(level);
    const int parentFactor = powerOfTwo(level);
    // True leaf quadrature weight: each leaf covers area 1/4^level split equally among its 4 corners.
    const float cornerWeight = 0.25f / static_cast<float>(1 << (2 * level));

    std::vector<glm::mat4> newMvps;
    std::vector<int> newLayers;
    const int baseLayer = quadTreeShadowMapSamples;

    for (int sample = 0; sample < 4; sample++) {
        const int ix = (sample % 2) * childFactor + (nodeIndex % parentFactor) * childFactor;
        const int iy = (sample / 2) * childFactor + (nodeIndex / parentFactor) * childFactor;
        const auto x = static_cast<size_t>(ix);
        const auto y = static_cast<size_t>(iy);

        if (quadTreeShadowMapIndices[x][y]) {
            if (const int index = quadTreeHash[x][y]; index >= 0 && index < ShadowParams::kMaxLightSamples) {
                params.accFactor[static_cast<size_t>(index)] += cornerWeight;
            }
            continue;
        }
        if (quadTreeShadowMapSamples >= kUniformSampleCount) {
            continue;
        }
        quadTreeShadowMapIndices[x][y] = true;

        const float aspect = static_cast<float>(shadowMapWidth) / static_cast<float>(shadowMapHeight);
        const glm::mat4 proj = glm::perspective(glm::radians(ctx.fov), aspect, ctx.zNear, ctx.zFar);
        const glm::mat4 view = glm::lookAt(quadTree.getEye(sample), quadTree.getAt(sample), light.up);
        const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
        const glm::mat4 mvp = proj * view * model;

        const int layer = quadTreeShadowMapSamples++;
        quadTreeHash[x][y] = layer;
        params.lightMVPs[static_cast<size_t>(layer)] = mvp;
        params.accFactor[static_cast<size_t>(layer)] += cornerWeight;
        newMvps.push_back(mvp);
        newLayers.push_back(layer);
    }

    renderBatchShadowMaps(ctx, newMvps, baseLayer);

    if (params.technique == TechniqueId::RBAdaptiveSampling && !newLayers.empty()) {
        const bool prevQuadTreeEval = std::exchange(params.quadTreeEvaluation, false);
        params.revectorizationQuadTreeEvaluation = false;
        for (const int layer : newLayers) {
            lightMVP = params.lightMVPs[static_cast<size_t>(layer)];
            params.currentShadowMapSample = layer;
            hardShadowFBO.bind();
            hardShadowFBO.attachColorLayer(discontinuityMapArray.id(), layer);
            glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
            displaySceneFromGBuffer(ctx, discontinuityShader);
            Framebuffer::unbind();
        }
        params.quadTreeEvaluation = prevQuadTreeEval;
    }
}

void SoftShadowRenderer::renderAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex) {
    if (quadTree.hasAnyChildren()) {
        const std::array<int, 4> childIndex = computeChildIndices(quadTree.getLevel(), nodeIndex);
        for (const auto [childNode, childIdx] : std::views::enumerate(childIndex)) {
            renderAreaLightSource(ctx, *quadTree.getChildNode(static_cast<int>(childNode)), childIdx);
        }
    } else {
        renderSubAreaLightSource(ctx, quadTree, nodeIndex);
    }
}

void SoftShadowRenderer::renderHSM(AppContext &ctx) {
    prepareMinMaxShader.use();
    prepareMinMaxShader.setUniform("width", shadowMapWidth);
    prepareMinMaxShader.setUniform("height", shadowMapHeight);
    prepareMinMaxShader.setUniform("HSMAlpha", ctx.shadowParams.HSMAlpha);
    prepareMinMaxShader.setUniform("HSMBeta", ctx.shadowParams.HSMBeta);
    glBindTextureUnit(0, shadowMapDepth.id());
    glBindImageTexture(0, hierarchicalShadowMapColor.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
    glDispatchCompute(ceilDiv(shadowMapWidth, 16), ceilDiv(shadowMapHeight, 16), 1u);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

    const int maxMip = floorLog2(shadowMapWidth);
    minMaxDownsampleShader.use();
    glBindTextureUnit(0, hierarchicalShadowMapColor.id());
    for (int iteration = 1; iteration <= maxMip; iteration++) {
        const int dstWidth = std::max(1, shadowMapWidth >> iteration);
        const int dstHeight = std::max(1, shadowMapHeight >> iteration);
        minMaxDownsampleShader.setUniform("dstWidth", dstWidth);
        minMaxDownsampleShader.setUniform("dstHeight", dstHeight);
        minMaxDownsampleShader.setUniform("srcLevel", iteration - 1);
        glBindImageTexture(0, hierarchicalShadowMapColor.id(), iteration, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
        glDispatchCompute(ceilDiv(dstWidth, 16), ceilDiv(dstHeight, 16), 1u);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    }
    ShaderProgram::unbind();
}

void SoftShadowRenderer::renderSAT([[maybe_unused]] AppContext &ctx) {
    ensureSatBuffers();
    // Double-precision 2D Summed-Area Table:
    // RowScan(shadowMapColor -> satTempSsbo) -> Transpose(satTemp -> satSsbo)
    // -> RowScan(satSsbo -> satTempSsbo) -> Transpose(satTemp -> satSsbo)
    const auto numRows = static_cast<GLuint>(shadowMapHeight);
    const auto transposeGroupsX = ceilDiv(shadowMapWidth, 16);
    const auto transposeGroupsY = ceilDiv(shadowMapHeight, 16);

    satRowScanShader.use();
    satRowScanShader.setUniform("width", shadowMapWidth);
    satRowScanShader.setUniform("readFromTexture", 1);
    glBindTextureUnit(0, shadowMapColor.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, satSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, satTempSsbo);
    glDispatchCompute(numRows, 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    satTransposeShader.use();
    satTransposeShader.setUniform("width", shadowMapWidth);
    satTransposeShader.setUniform("height", shadowMapHeight);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, satTempSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, satSsbo);
    glDispatchCompute(transposeGroupsX, transposeGroupsY, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    satRowScanShader.use();
    satRowScanShader.setUniform("width", shadowMapHeight);
    satRowScanShader.setUniform("readFromTexture", 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, satSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, satTempSsbo);
    glDispatchCompute(static_cast<GLuint>(shadowMapWidth), 1u, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    satTransposeShader.use();
    satTransposeShader.setUniform("width", shadowMapHeight);
    satTransposeShader.setUniform("height", shadowMapWidth);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, satTempSsbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, satSsbo);
    glDispatchCompute(transposeGroupsY, transposeGroupsX, 1u);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    ShaderProgram::unbind();
}

void SoftShadowRenderer::renderMonteCarlo(AppContext &ctx) {
    ensureAccurateSoftShadowResources(ctx, false);

    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    softShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT);
    Framebuffer::unbind();

    updateLight(ctx);
    light.eye = areaLightBase.eye;
    light.at = areaLightBase.at;

    ctx.shadowParams.renderFromCamera = true;
    ctx.shadowParams.renderFromGBuffer = true;
    ctx.renderGBuffer(light.eye);

    // Compute all 289 light MVP matrices on the light tangent plane and upload in one SSBO transfer
    const float aspect = static_cast<float>(shadowMapWidth) / static_cast<float>(shadowMapHeight);
    const glm::mat4 proj = glm::perspective(glm::radians(ctx.fov), aspect, ctx.zNear, ctx.zFar);
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    const TangentBasis basis = computeLightTangentBasis(areaLightBase);
    std::array<glm::mat4, kUniformSampleCount> sampleMvps{};
    for (int pointLightSample = 0; pointLightSample < kUniformSampleCount; pointLightSample++) {
        const glm::vec3 sampleEye =
            sampleUniformGrid(areaLightBase, basis, areaLightBase.eye, kUniformSampleCount, pointLightSample);
        const glm::vec3 sampleAt =
            sampleUniformGrid(areaLightBase, basis, areaLightBase.at, kUniformSampleCount, pointLightSample);
        const glm::mat4 view = glm::lookAt(sampleEye, sampleAt, light.up);
        const glm::mat4 mvp = proj * view * model;
        sampleMvps[static_cast<size_t>(pointLightSample)] = mvp;
        ctx.shadowParams.lightMVPs[static_cast<size_t>(pointLightSample)] = mvp;
    }
    lightMVP = sampleMvps.back();
    glNamedBufferSubData(lightMvpSsbo, 0, static_cast<GLsizeiptr>(sizeof(sampleMvps)), sampleMvps.data());

    // Render all 289 shadow map layers in a single instanced draw call
    beginShadowPrepGpuTiming();
    layeredShadowFBO.bind();
    glViewport(0, 0, shadowMapWidth, shadowMapHeight);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(4.0f, 20.0f);
    glDisable(GL_BLEND);
    glClear(GL_DEPTH_BUFFER_BIT);
    layeredShadowMapShader.use();
    layeredShadowMapShader.setUniform("baseLayer", 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, lightMvpSsbo);
    ctx.sceneBuffers.drawInstanced(kUniformSampleCount);
    ShaderProgram::unbind();
    glDisable(GL_POLYGON_OFFSET_FILL);
    Framebuffer::unbind();
    endShadowPrepGpuTiming();

    light.eye = areaLightBase.eye;
    light.at = areaLightBase.at;

    softShadowFBO.bind();
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    displaySceneFromGBuffer(ctx, accurateSoftShadowShader);
    Framebuffer::unbind();
}

void SoftShadowRenderer::renderAdaptiveLightSourceSampling(AppContext &ctx) {
    ShadowParams &params = ctx.shadowParams;
    const bool isRBAdaptive = (params.technique == TechniqueId::RBAdaptiveSampling);
    ensureAccurateSoftShadowResources(ctx, isRBAdaptive);

    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    softShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT);
    Framebuffer::unbind();

    if (isRBAdaptive) {
        const std::array<float, 4> clearVis{0.0f, 0.0f, 0.0f, 1.0f};
        glClearTexImage(visibilityColor.id(), 0, GL_RGBA, GL_FLOAT, clearVis.data());
    }

    updateLight(ctx);
    if (!quadTreeLightSource) {
        quadTreeLightSource.emplace(light);
    }
    QuadTreeLightSource &qt = *quadTreeLightSource;
    qt.setEye(light.eye);
    qt.setAt(light.at);
    if (!(isRBAdaptive && temporalCoherency && !firstFrame)) {
        qt.buildFirstLevel();
        firstFrame = false;
    } else {
        qt.updateReferenceSamples(qt.getEye(), qt.getAt());
    }

    light.eye = qt.getEye();
    light.at = qt.getAt();

    params.renderFromCamera = true;
    params.renderFromGBuffer = true;
    ctx.renderGBuffer(light.eye);

    std::ranges::fill(quadTreeShadowMapIndices | std::views::join, false);
    std::ranges::fill(quadTreeHash | std::views::join, -1);
    std::ranges::fill(params.accFactor, 0.0f);

    quadTreeShadowMapSamples = 0;
    params.quadTreeEvaluation = true;
    beginShadowPrepGpuTiming();
    // Clear all depth layers once per frame before BFS batched instanced shadow map draws.
    layeredShadowFBO.bind();
    glClear(GL_DEPTH_BUFFER_BIT);
    Framebuffer::unbind();
    evaluateAreaLightSourceBFS(ctx, qt);
    params.quadTreeEvaluation = false;

    renderAreaLightSource(ctx, qt, 0);
    endShadowPrepGpuTiming();

    tempShadowFBO.bind();
    tempShadowFBO.attachDepthTexture(tempShadowMapDepth.id());
    tempShadowFBO.attachColorTexture(tempShadowMapColor.id());
    Framebuffer::unbind();

    hardShadowFBO.bind();
    hardShadowFBO.attachColorTexture(hardShadowMapColor.id());
    Framebuffer::unbind();

    light.eye = qt.getEye();
    light.at = qt.getAt();

    params.numberOfSamples = quadTreeShadowMapSamples;
    if (quadTreeShadowMapSamples > 0) {
        lightMVP = params.lightMVPs[0];
    }
    adaptiveSamplingFinalRendering = true;
    softShadowFBO.bind();
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    if (isRBAdaptive) {
        params.revectorizationQuadTreeEvaluation = true;
        displaySceneFromGBuffer(ctx, revectorizationBasedAccurateSoftShadowShader);
        params.revectorizationQuadTreeEvaluation = false;
    } else {
        displaySceneFromGBuffer(ctx, accurateSoftShadowShader);
    }
    Framebuffer::unbind();
    adaptiveSamplingFinalRendering = false;

    if (isRBAdaptive) {
        if (params.useRPCF && quadTreeShadowMapSamples <= 9) {
            params.useRPCF = false;
        } else if (!params.useRPCF && quadTreeShadowMapSamples >= 81) {
            params.useRPCF = true;
        }
    }

    if (!(isRBAdaptive && temporalCoherency)) {
        quadTreeLightSource.emplace(light);
    }
}

void SoftShadowRenderer::computeEDT(AppContext &ctx) {
    ctx.ensurePba2DInitialized();

    const ShadowParams &params = ctx.shadowParams;
    ctx.pba2D.computeSoftShadowEDT(edtInputColor.id(), edtPositionColor.id(), params.shadowIntensity, ctx.zNear,
                                   ctx.zFar);

    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));

    hardShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.configureSeparableFilterUniforms(meanFilterShader, params.kernelSize, true, false, params.shadowIntensity);
    ctx.configurePhongUniforms(meanFilterShader, proj, view, model, light.eye, true);
    ctx.configureGBufferUniforms(meanFilterShader);
    ctx.configureLinearizationUniforms(meanFilterShader);
    ctx.fullscreenQuad.drawTexture(meanFilterShader, ctx.pba2D.outputTexture(), ctx.windowWidth, ctx.windowHeight,
                                   false);
    Framebuffer::unbind();

    softShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.configureSeparableFilterUniforms(meanFilterShader, params.kernelSize, false, true, params.shadowIntensity);
    ctx.configurePhongUniforms(meanFilterShader, proj, view, model, light.eye, true);
    ctx.configureGBufferUniforms(meanFilterShader);
    ctx.configureLinearizationUniforms(meanFilterShader);
    ctx.fullscreenQuad.drawTexture(meanFilterShader, hardShadowMapColor.id(), ctx.windowWidth, ctx.windowHeight, false);
    Framebuffer::unbind();
}

void SoftShadowRenderer::renderSoftShadows(AppContext &ctx) {
    ShadowParams &params = ctx.shadowParams;

    updateLight(ctx);
    params.renderFromCamera = true;
    params.renderFromGBuffer = true;
    ctx.renderGBuffer(light.eye);

    if (params.isSoftMomentOrExp()) {
        const auto preStart = std::chrono::steady_clock::now();
        ctx.recomputeSceneBounds();
        const auto preEnd = std::chrono::steady_clock::now();
        recordFramePreprocessMs(std::chrono::duration<double, std::milli>(preEnd - preStart).count());
    }

    glm::vec4 clearVal(1.0f, 1.0f, 0.0f, 1.0f);
    if (params.technique == TechniqueId::ESSM) {
        const float eNeg1 = std::exp(-12.0f);
        clearVal = glm::vec4(-eNeg1, eNeg1 * eNeg1, eNeg1, 1.0f);
    } else if (params.technique == TechniqueId::MSSM) {
        clearVal = msmFarPlaneClearValue();
    }
    shadowMapColor.setBorderColor(clearVal);

    beginShadowPrepGpuTiming();
    glClearColor(clearVal.x, clearVal.y, clearVal.z, clearVal.w);
    shadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromLightPOV(ctx);
    Framebuffer::unbind();

    if (params.isSoftMomentOrExp()) {
        shadowMapColor.generateMipmap();
    }

    if (params.useSAT && params.isSoftMomentOrExp()) {
        renderSAT(ctx);
    }

    if (params.useHierarchicalShadowMap) {
        renderHSM(ctx);
    }
    endShadowPrepGpuTiming();

    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);

    if (params.technique == TechniqueId::EDTSSM) {
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        softShadowFBO.bind();
        displaySceneFromGBuffer(ctx, smsrShader);
        Framebuffer::unbind();

        const glm::mat4 proj = ctx.cameraProjectionMatrix();
        const glm::mat4 view = ctx.cameraViewMatrix();
        const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));

        edtFBO.bind();
        glClear(GL_COLOR_BUFFER_BIT);
        glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
        ctx.configureSeparableFilterUniforms(edgeFilterShader, 1, false, false, params.shadowIntensity);
        ctx.configurePhongUniforms(edgeFilterShader, proj, view, model, light.eye, true);
        ctx.configureGBufferUniforms(edgeFilterShader);
        ctx.configureShadowUniforms(edgeFilterShader);
        ctx.configureLinearizationUniforms(edgeFilterShader);
        ctx.fullscreenQuad.drawTexture(edgeFilterShader, softShadowMapColor.id(), ctx.windowWidth, ctx.windowHeight,
                                       false);
        Framebuffer::unbind();

        computeEDT(ctx);
    } else {
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        softShadowFBO.bind();
        const ShaderProgram &shader =
            (params.technique == TechniqueId::RBSSM) ? rbssmShader : plausibleSoftShadowShader;
        displaySceneFromGBuffer(ctx, shader);
        Framebuffer::unbind();
    }
}

void SoftShadowRenderer::renderScreenSpaceSoftShadows(AppContext &ctx) {
    ShadowParams &params = ctx.shadowParams;

    updateLight(ctx);
    params.renderFromCamera = true;
    params.renderFromGBuffer = true;
    ctx.renderGBuffer(light.eye);

    beginShadowPrepGpuTiming();
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    shadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromLightPOV(ctx);
    Framebuffer::unbind();

    if (params.useHierarchicalShadowMap) {
        renderHSM(ctx);
    }
    endShadowPrepGpuTiming();

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    hardShadowFBO.bind();
    if (params.technique == TechniqueId::SSRBSSM) {
        displaySceneFromGBuffer(ctx, rsmssShader);
    } else if (params.technique == TechniqueId::SSEDTSSM) {
        displaySceneFromGBuffer(ctx, smsrShader);
    } else {
        displaySceneFromGBuffer(ctx, hardShadowShader);
    }
    Framebuffer::unbind();

    if (params.technique == TechniqueId::SSEDTSSM) {
        params.useHardShadowMap = true;
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        edtFBO.bind();
        displaySceneFromGBuffer(ctx, screenSpacePenumbraSizeEstimationShader);
        Framebuffer::unbind();
        params.useHardShadowMap = false;

        computeEDT(ctx);
    } else {
        const bool isSSPCSSOrSSSM = (params.technique == TechniqueId::SSPCSS || params.technique == TechniqueId::SSSM);
        if (isSSPCSSOrSSSM) {
            params.useHardShadowMap = true;
            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            partialBlockerFBO.bind();
            displaySceneFromGBuffer(ctx, partialBlockerSearchShader);
            Framebuffer::unbind();
            params.useHardShadowMap = false;
        }

        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        if (isSSPCSSOrSSSM) {
            params.usePartialAverageBlockerDepthMap = true;
            hardShadowFBO.bind();
        } else {
            params.useHardShadowMap = true;
            partialBlockerFBO.bind();
        }
        displaySceneFromGBuffer(ctx, partialShadowFilteringShader);
        Framebuffer::unbind();
        if (isSSPCSSOrSSSM) {
            params.usePartialAverageBlockerDepthMap = false;
        } else {
            params.useHardShadowMap = false;
        }

        if (isSSPCSSOrSSSM) {
            params.useHardShadowMap = true;
        } else {
            params.usePartialAverageBlockerDepthMap = true;
        }
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        softShadowFBO.bind();
        displaySceneFromGBuffer(ctx, screenSpaceSoftShadowShader);
        Framebuffer::unbind();
        if (isSSPCSSOrSSSM) {
            params.useHardShadowMap = false;
        } else {
            params.usePartialAverageBlockerDepthMap = false;
        }
    }

    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);
}

void SoftShadowRenderer::render(AppContext &ctx) {
    ensureInitialized(ctx);

    ShadowParams &params = ctx.shadowParams;
    params.shadowIntensity = ctx.shadowIntensity;
    params.blockerSearchSize = ctx.blockerSearchSize;
    params.windowWidth = ctx.windowWidth;
    params.windowHeight = ctx.windowHeight;

    if (params.technique == TechniqueId::MonteCarlo) {
        renderMonteCarlo(ctx);
    } else if (params.isAdaptiveSampling()) {
        renderAdaptiveLightSourceSampling(ctx);
    } else if (params.isScreenSpace()) {
        renderScreenSpaceSoftShadows(ctx);
    } else {
        renderSoftShadows(ctx);
    }

    updateLight(ctx);
    ctx.renderDeferredShading(softShadowMapColor.id(), light.eye);
}

void SoftShadowRenderer::setAdaptiveSamplingLowerAccuracy(AppContext &ctx) {
    ctx.shadowParams.adaptiveSamplingLowerAccuracy = true;
}

void SoftShadowRenderer::toggleSAT(AppContext &ctx) {
    ctx.shadowParams.useSAT = !ctx.shadowParams.useSAT;
}

void SoftShadowRenderer::adjustKernelSize(AppContext &ctx, int delta) {
    if (const int nextSize = ctx.shadowParams.kernelSize + delta; nextSize >= 1) {
        ctx.shadowParams.kernelSize = nextSize;
    }
}

glm::vec3 SoftShadowRenderer::getLightEye(const AppContext &ctx) const {
    return lightInitialized ? light.eye : ctx.computeLightPosition();
}

glm::vec3 SoftShadowRenderer::getLightAt(const AppContext &ctx) const {
    return lightInitialized ? light.at : ctx.lightAt;
}

void SoftShadowRenderer::cleanup() {
    if (std::exchange(initialized, false)) {
        layeredShadowMapShader.reset();
        hardShadowShader.reset();
        rsmssShader.reset();
        smsrShader.reset();
        discontinuityShader.reset();
        momentShader.reset();
        exponentialShader.reset();
        satRowScanShader.reset();
        satTransposeShader.reset();
        prepareMinMaxShader.reset();
        minMaxDownsampleShader.reset();
        partialBlockerSearchShader.reset();
        partialShadowFilteringShader.reset();
        screenSpacePenumbraSizeEstimationShader.reset();
        screenSpaceSoftShadowShader.reset();
        meanFilterShader.reset();
        edgeFilterShader.reset();
        quadTreeReprojectionShader.reset();
        quadTreeEvaluationShader.reset();
        revectorizationBasedQuadTreeReprojectionShader.reset();
        plausibleSoftShadowShader.reset();
        rbssmShader.reset();
        accurateSoftShadowShader.reset();
        revectorizationBasedAccurateSoftShadowShader.reset();

        shadowFBO.reset();
        tempShadowFBO.reset();
        layeredShadowFBO.reset();
        softShadowFBO.reset();
        hardShadowFBO.reset();
        partialBlockerFBO.reset();
        quadTreeReprojFBO.reset();
        edtFBO.reset();

        depthShadowMapArray.reset();
        discontinuityMapArray.reset();

        shadowMapDepth.reset();
        shadowMapColor.reset();
        tempShadowMapDepth.reset();
        tempShadowMapColor.reset();
        satShadowMapColor.reset();
        hierarchicalShadowMapColor.reset();
        softShadowMapColor.reset();
        hardShadowMapColor.reset();
        partialBlockerColor.reset();
        quadTreeReprojColor.reset();
        tempVisibilityColor.reset();
        visibilityColor.reset();
        edtInputColor.reset();
        edtPositionColor.reset();

        if (queryObjects[0] != 0) {
            glDeleteQueries(static_cast<GLsizei>(queryObjects.size()), queryObjects.data());
            queryObjects.fill(0u);
        }
        if (lightMvpSsbo != 0) {
            const GLuint released = std::exchange(lightMvpSsbo, 0u);
            glDeleteBuffers(1, &released);
        }
        if (satTempSsbo != 0 || satSsbo != 0) {
            const std::array<GLuint, 2> bufs{satTempSsbo, satSsbo};
            glDeleteBuffers(static_cast<GLsizei>(bufs.size()), bufs.data());
            satTempSsbo = 0;
            satSsbo = 0;
        }
        bilateralKernel.clear();
    }

    quadTreeLightSource.reset();
    lightInitialized = false;
}
