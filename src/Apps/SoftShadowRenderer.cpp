#include "Apps/SoftShadowRenderer.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <ranges>
#include <utility>
#include <glm/gtc/matrix_transform.hpp>
#ifdef RTS_HAS_CUDA
#include "EDT/pba2D.h"
#endif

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

glm::vec3 sampleUniformGrid(const Light &base, glm::vec3 sample, int numberOfPointLights, int sampleIndex) {
    const float halfSize = static_cast<float>(base.size) / 2.0f;
    const float factor = std::sqrt(static_cast<float>(numberOfPointLights));
    const float sampleSize = (factor - 1.0f) / 2.0f;
    const int factorInt = static_cast<int>(factor);
    const int col = sampleIndex % factorInt;
    const int row = sampleIndex / factorInt;

    sample[0] += ((static_cast<float>(col) - sampleSize) / sampleSize) * halfSize;
    sample[1] += ((static_cast<float>(row) - sampleSize) / sampleSize) * halfSize;
    return sample;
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

void SoftShadowRenderer::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    ensureLightCreated(ctx);
    glGenQueries(1, &queryObject);

    bilateralSigmaColor = 1.0f;
    bilateralSigmaSpace = 0.001f;
    bilateralKernel = buildBilateralSpatialKernel(ctx.shadowParams.kernelSize > 0 ? ctx.shadowParams.kernelSize : 15,
                                                  bilateralSigmaSpace);

    // 289-layer texture arrays for accurate soft shadows are allocated lazily on first use.
    shadowMapColor.createRGBA32F(shadowMapWidth, shadowMapHeight);
    tempShadowMapColor.createRGBA32F(shadowMapWidth, shadowMapHeight);
    satShadowMapColor.createRGBA32F(shadowMapWidth, shadowMapHeight);
    hierarchicalShadowMapColor.createRGBA32F(shadowMapWidth, shadowMapHeight);
    softShadowMapColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight);
    hardShadowMapColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST_MIPMAP_NEAREST);
    partialBlockerColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    quadTreeReprojColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    tempVisibilityColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    visibilityColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    cudaColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    cudaPositionColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);

    shadowMapDepth.createDepth32F(shadowMapWidth, shadowMapHeight);
    tempShadowMapDepth.createDepth32F(shadowMapWidth, shadowMapHeight);
    satShadowMapDepth.createDepth32F(shadowMapWidth, shadowMapHeight);
    hierarchicalShadowMapDepth.createDepth32F(shadowMapWidth, shadowMapHeight);
    softShadowMapDepth.createDepth32F(ctx.windowWidth, ctx.windowHeight);
    hardShadowMapDepth.createDepth32F(ctx.windowWidth, ctx.windowHeight);
    partialBlockerDepth.createDepth32F(ctx.windowWidth, ctx.windowHeight);
    quadTreeReprojDepth.createDepth32F(ctx.windowWidth, ctx.windowHeight);
    visibilityDepth.createDepth32F(ctx.windowWidth, ctx.windowHeight);
    cudaDepth.createDepth32F(ctx.windowWidth, ctx.windowHeight);

    shadowFBO.create(shadowMapDepth.id(), {shadowMapColor.id()});
    tempShadowFBO.create(tempShadowMapDepth.id(), {tempShadowMapColor.id()});
    satShadowFBO.create(satShadowMapDepth.id(), {satShadowMapColor.id()});
    hierarchicalShadowFBO.create(hierarchicalShadowMapDepth.id(), {hierarchicalShadowMapColor.id()});
    softShadowFBO.create(softShadowMapDepth.id(), {softShadowMapColor.id()});
    hardShadowFBO.create(hardShadowMapDepth.id(), {hardShadowMapColor.id()});
    partialBlockerFBO.create(partialBlockerDepth.id(), {partialBlockerColor.id()});
    quadTreeReprojFBO.create(quadTreeReprojDepth.id(), {quadTreeReprojColor.id(), tempVisibilityColor.id()});
    visibilityFBO.create(visibilityDepth.id(), {visibilityColor.id()});
    cudaFBO.create(cudaDepth.id(), {cudaColor.id(), cudaPositionColor.id()});

    clearImageShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/Image/Clear.frag");
    copyImageShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/Image/Copy.frag");
    hardShadowShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/HardShadow/HardShadow.frag");
    rsmssShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/HardShadow/FilteredRBSM.frag");
    smsrShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/HardShadow/NonConservativeRBSM.frag");
    discontinuityShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/HardShadow/Discontinuity.frag");
    exponentialShader = ShaderProgram::loadShadowMap("Shaders/SoftShadow/Exponential.frag");
    momentShader = ShaderProgram::loadShadowMap("Shaders/SoftShadow/Moments/Moments.frag");
    satHorizontalPassShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/Moments/SATHorizontalPass.frag");
    satVerticalPassShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/Moments/SATVerticalPass.frag");
    prepareMinMaxShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/Moments/PrepareMinMax.frag");
    minMaxShader = ShaderProgram::loadFullscreen("Shaders/SoftShadow/Moments/MinMax.frag");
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
    }
    if (needDiscontinuityArray && !discontinuityMapArray) {
        discontinuityMapArray.createRGBA8(ctx.windowWidth, ctx.windowHeight, kUniformSampleCount);
    }
}

#ifdef RTS_HAS_CUDA
void SoftShadowRenderer::ensureCudaInitialized(AppContext &ctx) {
    if (cudaInitialized) {
        return;
    }

    ctx.ensureCudaPbaInitialized();
    cudaGraphicsGLRegisterImage(&cudaResources[0], cudaColor.id(), GL_TEXTURE_2D, 0);
    cudaGraphicsGLRegisterImage(&cudaResources[1], cudaPositionColor.id(), GL_TEXTURE_2D, 0);
    cudaInitialized = true;
}
#endif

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

    using enum TechniqueId;
    switch (technique) {
    case PCSS:
        params.kernelSize = 15;
        break;
    case VSSM:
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
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    ShadowParams &params = ctx.shadowParams;
    if (!params.isAdaptiveSampling() || adaptiveSamplingFinalRendering) {
        updateLight(ctx);
        light.eye = flipLightForShading(light.eye);
    }

    shader.use();
    glDisable(GL_LIGHTING);
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);

    params.shadowMap = shadowMapDepth.id();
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
        params.SATShadowMap = params.useSAT ? satShadowMapColor.id() : shadowMapColor.id();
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
    ctx.fullscreenQuad.draw(shader);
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

bool SoftShadowRenderer::evaluateSubAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex) {
    ShadowParams &params = ctx.shadowParams;
    const bool isRBAdaptive = (params.technique == TechniqueId::RBAdaptiveSampling);
    const int level = quadTree.getLevel();
    const int childFactor = 16 / powerOfTwo(level);
    const int parentFactor = powerOfTwo(level);

    for (int index = 0; index < 4; index++) {
        const int ix = (index % 2) * childFactor + (nodeIndex % parentFactor) * childFactor;
        const int iy = (index / 2) * childFactor + (nodeIndex / parentFactor) * childFactor;
        const auto x = static_cast<size_t>(ix);
        const auto y = static_cast<size_t>(iy);

        if (quadTreeShadowMapIndices[x][y]) {
            params.localQuadTreeHash[static_cast<size_t>(index)] = quadTreeHash[x][y];
            continue;
        }
        quadTreeShadowMapIndices[x][y] = true;

        light.eye = quadTree.getEye(index);
        light.at = quadTree.getAt(index);

        quadTreeHash[x][y] = quadTreeShadowMapSamples;
        params.localQuadTreeHash[static_cast<size_t>(index)] = quadTreeShadowMapSamples;

        tempShadowFBO.bind();
        tempShadowFBO.attachDepthLayer(depthShadowMapArray.id(), quadTreeShadowMapSamples);
        tempShadowFBO.attachColorTexture(tempShadowMapColor.id());
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromLightPOV(ctx);
        Framebuffer::unbind();

        if (isRBAdaptive) {
            hardShadowFBO.bind();
            hardShadowFBO.attachDepthTexture(hardShadowMapDepth.id());
            hardShadowFBO.attachColorLayer(discontinuityMapArray.id(), quadTreeShadowMapSamples);

            params.currentShadowMapSample = quadTreeShadowMapSamples;
            params.revectorizationQuadTreeEvaluation = false;
            const bool prevQuadTreeEvaluation = std::exchange(params.quadTreeEvaluation, false);

            glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            displaySceneFromGBuffer(ctx, discontinuityShader);
            Framebuffer::unbind();
            params.quadTreeEvaluation = prevQuadTreeEvaluation;
        }

        params.lightMVPs[static_cast<size_t>(quadTreeShadowMapSamples)] = lightMVP;
        quadTreeShadowMapSamples++;
    }
    glFinish();

    light.eye = quadTree.getEye();
    light.at = quadTree.getAt();

    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);

    if (isRBAdaptive) {
        params.revectorizationQuadTreeEvaluation = true;
        params.quadTreeLevel = level;
    }

    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    quadTreeReprojFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (params.revectorizationQuadTreeEvaluation) {
        displaySceneFromGBuffer(ctx, revectorizationBasedQuadTreeReprojectionShader);
    } else {
        displaySceneFromGBuffer(ctx, quadTreeReprojectionShader);
    }
    Framebuffer::unbind();
    glFinish();

    if (isRBAdaptive) {
        visibilityFBO.bind();
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
        ctx.fullscreenQuad.drawTexture(copyImageShader, tempVisibilityColor.id(), ctx.windowWidth, ctx.windowHeight);
        Framebuffer::unbind();
        glFinish();
        params.revectorizationQuadTreeEvaluation = false;
    }

    const int div = computeEvaluationDivisor(level, isRBAdaptive, params.useRPCF, params.adaptiveSamplingLowerAccuracy);

    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glBeginQuery(GL_SAMPLES_PASSED, queryObject);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth / div, ctx.windowHeight / div);
    ctx.fullscreenQuad.drawTexture(quadTreeEvaluationShader, quadTreeReprojColor.id(), ctx.windowWidth / div,
                                   ctx.windowHeight / div);
    glEndQuery(GL_SAMPLES_PASSED);
    Framebuffer::unbind();

    GLuint output = 0;
    glGetQueryObjectuiv(queryObject, GL_QUERY_RESULT, &output);
    glFinish();
    return output != 0;
}

void SoftShadowRenderer::evaluateAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex) {
    if (quadTree.getLevel() == maxLevel) {
        return;
    }

    const std::array<int, 4> childIndex = computeChildIndices(quadTree.getLevel(), nodeIndex);

    if (ctx.shadowParams.technique == TechniqueId::RBAdaptiveSampling && temporalCoherency) {
        if (quadTree.getLevel() == 0) {
            evaluateSubAreaLightSource(ctx, quadTree, nodeIndex);
        }

        if (quadTree.hasAnyChildren()) {
            if (std::ranges::none_of(std::array{0, 1, 2, 3},
                                     [&](int idx) { return quadTree.getChildNode(idx)->hasAnyChildren(); })) {
                const bool isSubdivisionRequired = evaluateSubAreaLightSource(ctx, quadTree, nodeIndex);
                if (!isSubdivisionRequired) {
                    quadTree.condense();
                    return;
                }
            }

            for (const auto [childNode, childIdx] : std::views::enumerate(childIndex)) {
                evaluateAreaLightSource(ctx, *quadTree.getChildNode(static_cast<int>(childNode)), childIdx);
            }
            return;
        }
    }

    const bool isSubdivisionRequired = evaluateSubAreaLightSource(ctx, quadTree, nodeIndex);
    if (isSubdivisionRequired) {
        quadTree.subdivide();
        for (const auto [childNode, childIdx] : std::views::enumerate(childIndex)) {
            evaluateAreaLightSource(ctx, *quadTree.getChildNode(static_cast<int>(childNode)), childIdx);
        }
    }
}

void SoftShadowRenderer::renderSubAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex) {
    ShadowParams &params = ctx.shadowParams;
    const int level = quadTree.getLevel();
    const int childFactor = 16 / powerOfTwo(level);
    const int parentFactor = powerOfTwo(level);

    for (int sample = 0; sample < 4; sample++) {
        const int ix = (sample % 2) * childFactor + (nodeIndex % parentFactor) * childFactor;
        const int iy = (sample / 2) * childFactor + (nodeIndex / parentFactor) * childFactor;
        const auto x = static_cast<size_t>(ix);
        const auto y = static_cast<size_t>(iy);

        if (quadTreeShadowMapIndices[x][y]) {
            if (const int index = quadTreeHash[x][y]; index >= 0 && index < ShadowParams::kMaxLightSamples) {
                params.accFactor[static_cast<size_t>(index)] = static_cast<float>(level);
            }
            continue;
        }
        quadTreeShadowMapIndices[x][y] = true;

        light.eye = quadTree.getEye(sample);
        light.at = quadTree.getAt(sample);

        tempShadowFBO.bind();
        tempShadowFBO.attachDepthLayer(depthShadowMapArray.id(), quadTreeShadowMapSamples);
        tempShadowFBO.attachColorTexture(tempShadowMapColor.id());
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromLightPOV(ctx);
        Framebuffer::unbind();

        quadTreeHash[x][y] = quadTreeShadowMapSamples;
        params.lightMVPs[static_cast<size_t>(quadTreeShadowMapSamples)] = lightMVP;
        params.accFactor[static_cast<size_t>(quadTreeShadowMapSamples)] = static_cast<float>(level);
        quadTreeShadowMapSamples++;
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
    hierarchicalShadowFBO.bind();
    hierarchicalShadowFBO.attachDepthTexture(hierarchicalShadowMapDepth.id());
    hierarchicalShadowFBO.attachColorTexture(hierarchicalShadowMapColor.id(), 0, 0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, shadowMapWidth, shadowMapHeight);
    prepareMinMaxShader.use();
    prepareMinMaxShader.setUniform("HSMAlpha", ctx.shadowParams.HSMAlpha);
    prepareMinMaxShader.setUniform("HSMBeta", ctx.shadowParams.HSMBeta);
    ctx.fullscreenQuad.drawTexture(prepareMinMaxShader, shadowMapDepth.id(), shadowMapWidth, shadowMapHeight);
    Framebuffer::unbind();

    const int m = floorLog2(shadowMapWidth);
    for (int iteration = 1; iteration < m; iteration++) {
        const int factor = powerOfTwo(iteration);

        tempShadowFBO.bind();
        tempShadowFBO.attachDepthTexture(tempShadowMapDepth.id());
        tempShadowFBO.attachColorTexture(tempShadowMapColor.id(), 0, iteration);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, shadowMapWidth / factor, shadowMapHeight / factor);
        minMaxShader.use();
        minMaxShader.setUniform("iteration", iteration);
        ctx.fullscreenQuad.drawTexture(minMaxShader, hierarchicalShadowMapColor.id(), shadowMapWidth / factor,
                                       shadowMapHeight / factor);
        Framebuffer::unbind();

        hierarchicalShadowFBO.bind();
        hierarchicalShadowFBO.attachDepthTexture(hierarchicalShadowMapDepth.id());
        hierarchicalShadowFBO.attachColorTexture(hierarchicalShadowMapColor.id(), 0, iteration);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, shadowMapWidth / factor, shadowMapHeight / factor);
        ctx.fullscreenQuad.drawTexture(copyImageShader, tempShadowMapColor.id(), shadowMapWidth / factor,
                                       shadowMapHeight / factor);
        Framebuffer::unbind();
    }

    tempShadowFBO.bind();
    tempShadowFBO.attachDepthTexture(tempShadowMapDepth.id());
    tempShadowFBO.attachColorTexture(tempShadowMapColor.id(), 0, 0);
    Framebuffer::unbind();
}

void SoftShadowRenderer::renderMonteCarlo(AppContext &ctx) {
    ensureAccurateSoftShadowResources(ctx, false);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    softShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.fullscreenQuad.drawTexture(clearImageShader, shadowMapColor.id(), ctx.windowWidth, ctx.windowHeight);
    Framebuffer::unbind();

    updateLight(ctx);
    light.eye = areaLightBase.eye;
    light.at = areaLightBase.at;

    ctx.shadowParams.renderFromCamera = true;
    ctx.shadowParams.renderFromGBuffer = true;
    ctx.renderGBuffer(flipLightForShading(light.eye));

    for (int pointLightSample = 0; pointLightSample < kUniformSampleCount; pointLightSample++) {
        light.eye = sampleUniformGrid(areaLightBase, areaLightBase.eye, kUniformSampleCount, pointLightSample);
        light.at = sampleUniformGrid(areaLightBase, areaLightBase.at, kUniformSampleCount, pointLightSample);

        tempShadowFBO.bind();
        tempShadowFBO.attachDepthLayer(depthShadowMapArray.id(), pointLightSample);
        tempShadowFBO.attachColorTexture(tempShadowMapColor.id());
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromLightPOV(ctx);
        Framebuffer::unbind();

        ctx.shadowParams.lightMVPs[static_cast<size_t>(pointLightSample)] = lightMVP;
    }

    tempShadowFBO.bind();
    tempShadowFBO.attachDepthTexture(tempShadowMapDepth.id());
    tempShadowFBO.attachColorTexture(tempShadowMapColor.id());
    Framebuffer::unbind();

    light.eye = areaLightBase.eye;
    light.at = areaLightBase.at;

    softShadowFBO.bind();
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromGBuffer(ctx, accurateSoftShadowShader);
    Framebuffer::unbind();
    glFinish();
}

void SoftShadowRenderer::renderAdaptiveLightSourceSampling(AppContext &ctx) {
    ShadowParams &params = ctx.shadowParams;
    const bool isRBAdaptive = (params.technique == TechniqueId::RBAdaptiveSampling);
    ensureAccurateSoftShadowResources(ctx, isRBAdaptive);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    softShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.fullscreenQuad.drawTexture(clearImageShader, shadowMapColor.id(), ctx.windowWidth, ctx.windowHeight);
    Framebuffer::unbind();

    updateLight(ctx);
    if (!quadTreeLightSource) {
        quadTreeLightSource.emplace(light);
    }
    QuadTreeLightSource &qt = *quadTreeLightSource;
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
    ctx.renderGBuffer(flipLightForShading(light.eye));

    std::ranges::fill(quadTreeShadowMapIndices | std::views::join, false);
    std::ranges::fill(quadTreeHash | std::views::join, -1);

    quadTreeShadowMapSamples = 0;
    params.quadTreeEvaluation = true;
    evaluateAreaLightSource(ctx, qt, qt.getLevel());
    params.quadTreeEvaluation = false;

    renderAreaLightSource(ctx, qt, qt.getLevel());

    tempShadowFBO.bind();
    tempShadowFBO.attachDepthTexture(tempShadowMapDepth.id());
    tempShadowFBO.attachColorTexture(tempShadowMapColor.id());
    Framebuffer::unbind();

    hardShadowFBO.bind();
    hardShadowFBO.attachDepthTexture(hardShadowMapDepth.id());
    hardShadowFBO.attachColorTexture(hardShadowMapColor.id());
    Framebuffer::unbind();

    light.eye = qt.getEye();
    light.at = qt.getAt();

    params.numberOfSamples = quadTreeShadowMapSamples;
    adaptiveSamplingFinalRendering = true;
    softShadowFBO.bind();
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (isRBAdaptive) {
        params.revectorizationQuadTreeEvaluation = true;
        displaySceneFromGBuffer(ctx, revectorizationBasedAccurateSoftShadowShader);
        params.revectorizationQuadTreeEvaluation = false;
    } else {
        displaySceneFromGBuffer(ctx, accurateSoftShadowShader);
    }
    Framebuffer::unbind();
    adaptiveSamplingFinalRendering = false;
    glFinish();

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

#ifdef RTS_HAS_CUDA
void SoftShadowRenderer::computeEDT(AppContext &ctx) {
    ensureCudaInitialized(ctx);

    const ShadowParams &params = ctx.shadowParams;
    pbaCudaBindTexture(cudaResources.data());
    pba2DSoftShadowVoronoiDiagram(16, 16, 16, params.shadowIntensity);
    pbaCudaUnbindTexture(cudaResources.data());

    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));

    hardShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.configureSeparableFilterUniforms(meanFilterShader, params.kernelSize, true, false, params.shadowIntensity);
    ctx.configurePhongUniforms(meanFilterShader, proj, view, model, light.eye, true);
    ctx.configureGBufferUniforms(meanFilterShader);
    ctx.configureLinearizationUniforms(meanFilterShader);
    ctx.fullscreenQuad.drawTexture(meanFilterShader, cudaColor.id(), ctx.windowWidth, ctx.windowHeight);
    Framebuffer::unbind();

    softShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.configureSeparableFilterUniforms(meanFilterShader, params.kernelSize, false, true, params.shadowIntensity);
    ctx.configurePhongUniforms(meanFilterShader, proj, view, model, light.eye, true);
    ctx.configureGBufferUniforms(meanFilterShader);
    ctx.configureLinearizationUniforms(meanFilterShader);
    ctx.fullscreenQuad.drawTexture(meanFilterShader, hardShadowMapColor.id(), ctx.windowWidth, ctx.windowHeight);
    Framebuffer::unbind();
}
#endif

void SoftShadowRenderer::renderSoftShadows(AppContext &ctx) {
    ShadowParams &params = ctx.shadowParams;

    updateLight(ctx);
    params.renderFromCamera = true;
    params.renderFromGBuffer = true;
    ctx.renderGBuffer(flipLightForShading(light.eye));

    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    shadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromLightPOV(ctx);
    Framebuffer::unbind();

    shadowMapColor.generateMipmap();

    if (params.useSAT) {
        const int m = floorLog2(shadowMapWidth);
        for (int iteration = 0; iteration < m; iteration++) {
            tempShadowFBO.bind();
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            glViewport(0, 0, shadowMapWidth, shadowMapHeight);
            satHorizontalPassShader.use();
            satHorizontalPassShader.setUniform("iteration", iteration);
            const GLuint srcTex = (iteration == 0) ? shadowMapColor.id() : satShadowMapColor.id();
            ctx.fullscreenQuad.drawTexture(satHorizontalPassShader, srcTex, shadowMapWidth, shadowMapHeight);
            Framebuffer::unbind();

            satShadowFBO.bind();
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            glViewport(0, 0, shadowMapWidth, shadowMapHeight);
            satVerticalPassShader.use();
            satVerticalPassShader.setUniform("iteration", iteration);
            ctx.fullscreenQuad.drawTexture(satVerticalPassShader, tempShadowMapColor.id(), shadowMapWidth,
                                           shadowMapHeight);
            Framebuffer::unbind();
        }
    }

    if (params.useHierarchicalShadowMap) {
        renderHSM(ctx);
    }

    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);

    if (params.technique == TechniqueId::EDTSSM) {
#ifdef RTS_HAS_CUDA
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        softShadowFBO.bind();
        displaySceneFromGBuffer(ctx, smsrShader);
        Framebuffer::unbind();

        const glm::mat4 proj = ctx.cameraProjectionMatrix();
        const glm::mat4 view = ctx.cameraViewMatrix();
        const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));

        cudaFBO.bind();
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
        ctx.configureSeparableFilterUniforms(edgeFilterShader, 1, false, false, params.shadowIntensity);
        ctx.configurePhongUniforms(edgeFilterShader, proj, view, model, light.eye, true);
        ctx.configureGBufferUniforms(edgeFilterShader);
        ctx.configureShadowUniforms(edgeFilterShader);
        ctx.configureLinearizationUniforms(edgeFilterShader);
        ctx.fullscreenQuad.drawTexture(edgeFilterShader, softShadowMapColor.id(), ctx.windowWidth, ctx.windowHeight);
        Framebuffer::unbind();

        computeEDT(ctx);
#endif
    } else {
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        softShadowFBO.bind();
        glBeginQuery(GL_SAMPLES_PASSED, queryObject);
        const ShaderProgram &shader =
            (params.technique == TechniqueId::RBSSM) ? rbssmShader : plausibleSoftShadowShader;
        displaySceneFromGBuffer(ctx, shader);
        glEndQuery(GL_SAMPLES_PASSED);
        Framebuffer::unbind();
        GLuint output = 0;
        glGetQueryObjectuiv(queryObject, GL_QUERY_RESULT, &output);
    }
}

void SoftShadowRenderer::renderScreenSpaceSoftShadows(AppContext &ctx) {
    ShadowParams &params = ctx.shadowParams;

    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    ctx.fullscreenQuad.drawTexture(clearImageShader, shadowMapColor.id(), shadowMapWidth, shadowMapHeight);

    updateLight(ctx);
    params.renderFromCamera = true;
    params.renderFromGBuffer = true;
    ctx.renderGBuffer(flipLightForShading(light.eye));

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    shadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromLightPOV(ctx);
    Framebuffer::unbind();

    if (params.useHierarchicalShadowMap) {
        renderHSM(ctx);
    }

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    hardShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (params.technique == TechniqueId::SSRBSSM) {
        displaySceneFromGBuffer(ctx, rsmssShader);
    } else if (params.technique == TechniqueId::SSEDTSSM) {
        displaySceneFromGBuffer(ctx, smsrShader);
    } else {
        displaySceneFromGBuffer(ctx, hardShadowShader);
    }
    Framebuffer::unbind();

    if (params.technique == TechniqueId::SSEDTSSM) {
#ifdef RTS_HAS_CUDA
        params.useHardShadowMap = true;
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        cudaFBO.bind();
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromGBuffer(ctx, screenSpacePenumbraSizeEstimationShader);
        Framebuffer::unbind();
        params.useHardShadowMap = false;

        computeEDT(ctx);
#endif
    } else {
        const bool isSSPCSSOrSSSM = (params.technique == TechniqueId::SSPCSS || params.technique == TechniqueId::SSSM);
        if (isSSPCSSOrSSSM) {
            params.useHardShadowMap = true;
            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            partialBlockerFBO.bind();
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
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
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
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
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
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
    const glm::vec3 shadingLightEye = flipLightForShading(light.eye);
    ctx.renderDeferredShading(softShadowMapColor.id(), shadingLightEye);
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
#ifdef RTS_HAS_CUDA
    if (std::exchange(cudaInitialized, false)) {
        for (cudaGraphicsResource_t &res : cudaResources) {
            if (res != nullptr) {
                cudaGraphicsUnregisterResource(std::exchange(res, nullptr));
            }
        }
    }
#endif

    if (std::exchange(initialized, false)) {
        clearImageShader.reset();
        copyImageShader.reset();
        hardShadowShader.reset();
        rsmssShader.reset();
        smsrShader.reset();
        discontinuityShader.reset();
        momentShader.reset();
        exponentialShader.reset();
        satHorizontalPassShader.reset();
        satVerticalPassShader.reset();
        prepareMinMaxShader.reset();
        minMaxShader.reset();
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
        satShadowFBO.reset();
        hierarchicalShadowFBO.reset();
        softShadowFBO.reset();
        hardShadowFBO.reset();
        partialBlockerFBO.reset();
        quadTreeReprojFBO.reset();
        visibilityFBO.reset();
        cudaFBO.reset();

        depthShadowMapArray.reset();
        discontinuityMapArray.reset();

        shadowMapDepth.reset();
        shadowMapColor.reset();
        tempShadowMapDepth.reset();
        tempShadowMapColor.reset();
        satShadowMapDepth.reset();
        satShadowMapColor.reset();
        hierarchicalShadowMapDepth.reset();
        hierarchicalShadowMapColor.reset();
        softShadowMapDepth.reset();
        softShadowMapColor.reset();
        hardShadowMapDepth.reset();
        hardShadowMapColor.reset();
        partialBlockerDepth.reset();
        partialBlockerColor.reset();
        quadTreeReprojDepth.reset();
        quadTreeReprojColor.reset();
        tempVisibilityColor.reset();
        visibilityDepth.reset();
        visibilityColor.reset();
        cudaDepth.reset();
        cudaColor.reset();
        cudaPositionColor.reset();

        if (queryObject != 0) {
            const GLuint released = std::exchange(queryObject, 0u);
            glDeleteQueries(1, &released);
        }
        bilateralKernel.clear();
    }

    quadTreeLightSource.reset();
    lightInitialized = false;
}
