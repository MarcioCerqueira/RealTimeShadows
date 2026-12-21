#include "Apps/SoftShadowRenderer.h"

#include <algorithm>
#include <bit>
#include <ranges>
#include <type_traits>
#include <utility>
#include "Viewers/shader.h"
#ifdef RTS_HAS_CUDA
#include "EDT/pba2D.h"
#endif

namespace {

enum class SoftTextureSlot : std::uint8_t {
    SHADOW_MAP_DEPTH = 0,
    SHADOW_MAP_COLOR = 1,
    TEMP_SHADOW_MAP_DEPTH = 2,
    TEMP_SHADOW_MAP_COLOR = 3,
    SAT_SHADOW_MAP_DEPTH = 4,
    SAT_SHADOW_MAP_COLOR = 5,
    HIERARCHICAL_SHADOW_MAP_DEPTH = 6,
    HIERARCHICAL_SHADOW_MAP_COLOR = 7,
    SOFT_SHADOW_MAP_DEPTH = 8,
    SOFT_SHADOW_MAP_COLOR = 9,
    HARD_SHADOW_MAP_DEPTH = 10,
    HARD_SHADOW_MAP_COLOR = 11,
    GBUFFER_MAP_DEPTH = 12,
    VERTEX_MAP_COLOR = 13,
    NORMAL_MAP_COLOR = 14,
    TEXTURE_MAP_COLOR = 15,
    PARTIAL_BLOCKER_SEARCH_MAP_DEPTH = 16,
    PARTIAL_BLOCKER_SEARCH_MAP_COLOR = 17,
    QUAD_TREE_REPROJECTION_DEPTH = 18,
    QUAD_TREE_REPROJECTION_COLOR = 19,
    TEMP_VISIBILITY_MAP_COLOR = 20,
    VISIBILITY_MAP_DEPTH = 21,
    VISIBILITY_MAP_COLOR = 22,
    CUDA_MAP_DEPTH = 23,
    CUDA_MAP_COLOR = 24,
    CUDA_POSITION_MAP_COLOR = 25
};

enum class SoftFramebufferSlot : std::uint8_t {
    SHADOW_FRAMEBUFFER = 0,
    TEMP_SHADOW_FRAMEBUFFER = 1,
    SAT_SHADOW_FRAMEBUFFER = 2,
    HIERARCHICAL_SHADOW_FRAMEBUFFER = 3,
    SOFT_SHADOW_FRAMEBUFFER = 4,
    HARD_SHADOW_FRAMEBUFFER = 5,
    GBUFFER_FRAMEBUFFER = 6,
    PARTIAL_BLOCKER_SEARCH_MAP_FRAMEBUFFER = 7,
    QUAD_TREE_REPROJECTION_FRAMEBUFFER = 8,
    VISIBILITY_FRAMEBUFFER = 9,
    CUDA_FRAMEBUFFER = 10
};

template <typename Enum>
    requires std::is_scoped_enum_v<Enum>
constexpr size_t slotIndex(Enum slot) noexcept {
    return static_cast<size_t>(std::to_underlying(slot));
}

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

} // namespace

void SoftShadowRenderer::ensureLightSourcesCreated(AppContext &ctx) {
    if (lightSource) {
        return;
    }

    lightSource = std::make_unique<LightSource>();
    lightSource->setAt(ctx.sceneLoader->getLightAt());
    lightSource->setUp(glm::vec3(0.0f, 0.0f, 1.0f));
    lightSource->setSize(16);

    uniformSampledLightSource = std::make_unique<UniformSampledLightSource>(*lightSource, 289);
    quadTreeLightSource = std::make_unique<QuadTreeLightSource>(*lightSource);
}

void SoftShadowRenderer::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    ensureLightSourcesCreated(ctx);

    glGenTextures(static_cast<GLsizei>(textureArray.size()), textureArray.data());
    glGenTextures(static_cast<GLsizei>(textures.size()), textures.data());
    glGenFramebuffers(static_cast<GLsizei>(frameBuffer.size()), frameBuffer.data());
    glGenQueries(1, &queryObject);

    bilateralFilter = std::make_unique<Filter>();
    bilateralFilter->setSigmaColor(1.0f);
    bilateralFilter->setSigmaSpace(0.001f);
    bilateralFilter->buildBilateralKernel(ctx.shadowParams.kernelSize > 0 ? ctx.shadowParams.kernelSize : 15);

    const float *nullFloat = nullptr;
    // 289-layer texture arrays for accurate soft shadows are allocated lazily on first use.
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::SHADOW_MAP_COLOR)], shadowMapWidth,
                                      shadowMapHeight);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_COLOR)],
                                      shadowMapWidth, shadowMapHeight);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::SAT_SHADOW_MAP_COLOR)],
                                      shadowMapWidth, shadowMapHeight);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::HIERARCHICAL_SHADOW_MAP_COLOR)],
                                      shadowMapWidth, shadowMapHeight);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::SOFT_SHADOW_MAP_COLOR)],
                                      ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::HARD_SHADOW_MAP_COLOR)],
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST_MIPMAP_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::VERTEX_MAP_COLOR)],
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::NORMAL_MAP_COLOR)],
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::TEXTURE_MAP_COLOR)],
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::PARTIAL_BLOCKER_SEARCH_MAP_COLOR)],
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::QUAD_TREE_REPROJECTION_COLOR)],
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::TEMP_VISIBILITY_MAP_COLOR)],
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::VISIBILITY_MAP_COLOR)],
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::CUDA_MAP_COLOR)], ctx.windowWidth,
                                      ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[slotIndex(SoftTextureSlot::CUDA_POSITION_MAP_COLOR)],
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST);

    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[slotIndex(SoftTextureSlot::SHADOW_MAP_DEPTH)],
                                                shadowMapWidth, shadowMapHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_DEPTH)],
                                                shadowMapWidth, shadowMapHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[slotIndex(SoftTextureSlot::SAT_SHADOW_MAP_DEPTH)],
                                                shadowMapWidth, shadowMapHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat,
                                                textures[slotIndex(SoftTextureSlot::HIERARCHICAL_SHADOW_MAP_DEPTH)],
                                                shadowMapWidth, shadowMapHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[slotIndex(SoftTextureSlot::SOFT_SHADOW_MAP_DEPTH)],
                                                ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[slotIndex(SoftTextureSlot::HARD_SHADOW_MAP_DEPTH)],
                                                ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[slotIndex(SoftTextureSlot::GBUFFER_MAP_DEPTH)],
                                                ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat,
                                                textures[slotIndex(SoftTextureSlot::PARTIAL_BLOCKER_SEARCH_MAP_DEPTH)],
                                                ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat,
                                                textures[slotIndex(SoftTextureSlot::QUAD_TREE_REPROJECTION_DEPTH)],
                                                ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[slotIndex(SoftTextureSlot::VISIBILITY_MAP_DEPTH)],
                                                ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[slotIndex(SoftTextureSlot::CUDA_MAP_DEPTH)],
                                                ctx.windowWidth, ctx.windowHeight);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SHADOW_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::SHADOW_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::SHADOW_MAP_COLOR)], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::TEMP_SHADOW_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_COLOR)], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SAT_SHADOW_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::SAT_SHADOW_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::SAT_SHADOW_MAP_COLOR)], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SOFT_SHADOW_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::SOFT_SHADOW_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::SOFT_SHADOW_MAP_COLOR)], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::HARD_SHADOW_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::HARD_SHADOW_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::HARD_SHADOW_MAP_COLOR)], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    constexpr auto bufs = std::to_array<GLenum>({GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2});
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::GBUFFER_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::GBUFFER_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::VERTEX_MAP_COLOR)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::NORMAL_MAP_COLOR)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::TEXTURE_MAP_COLOR)], 0);
    glDrawBuffers(static_cast<GLsizei>(bufs.size()), bufs.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER,
                      frameBuffer[slotIndex(SoftFramebufferSlot::PARTIAL_BLOCKER_SEARCH_MAP_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::PARTIAL_BLOCKER_SEARCH_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::PARTIAL_BLOCKER_SEARCH_MAP_COLOR)], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::QUAD_TREE_REPROJECTION_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::QUAD_TREE_REPROJECTION_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::QUAD_TREE_REPROJECTION_COLOR)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::TEMP_VISIBILITY_MAP_COLOR)], 0);
    glDrawBuffers(2, bufs.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::VISIBILITY_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::VISIBILITY_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::VISIBILITY_MAP_COLOR)], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    constexpr auto cudaBufferAttachments = std::to_array<GLenum>({GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1});
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::CUDA_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::CUDA_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::CUDA_MAP_COLOR)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::CUDA_POSITION_MAP_COLOR)], 0);
    glDrawBuffers(static_cast<GLsizei>(cudaBufferAttachments.size()), cudaBufferAttachments.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    clearImageShader = loadShaderProgram("Shaders/SoftShadow/Image/Clear");
    copyImageShader = loadShaderProgram("Shaders/SoftShadow/Image/Copy");
    hardShadowShader = loadShaderProgram("Shaders/SoftShadow/HardShadow/HardShadow");
    rsmssShader = loadShaderProgram("Shaders/SoftShadow/HardShadow/FilteredRBSM");
    smsrShader = loadShaderProgram("Shaders/SoftShadow/HardShadow/NonConservativeRBSM");
    discontinuityShader = loadShaderProgram("Shaders/SoftShadow/HardShadow/Discontinuity");
    exponentialShader = loadShaderProgram("Shaders/SoftShadow/Exponential");
    momentShader = loadShaderProgram("Shaders/SoftShadow/Moments/Moments");
    satHorizontalPassShader = loadShaderProgram("Shaders/SoftShadow/Moments/SATHorizontalPass");
    satVerticalPassShader = loadShaderProgram("Shaders/SoftShadow/Moments/SATVerticalPass");
    prepareMinMaxShader = loadShaderProgram("Shaders/SoftShadow/Moments/PrepareMinMax");
    minMaxShader = loadShaderProgram("Shaders/SoftShadow/Moments/MinMax");
    partialBlockerSearchShader = loadShaderProgram("Shaders/SoftShadow/ScreenSpace/PartialAverageBlockerDepth");
    partialShadowFilteringShader = loadShaderProgram("Shaders/SoftShadow/ScreenSpace/PartialShadowFiltering");
    screenSpacePenumbraSizeEstimationShader =
        loadShaderProgram("Shaders/SoftShadow/ScreenSpace/ScreenSpacePenumbraSizeEstimation");
    screenSpaceSoftShadowShader = loadShaderProgram("Shaders/SoftShadow/ScreenSpace/ScreenSpaceSoftShadow");
    meanFilterShader = loadShaderProgram("Shaders/SoftShadow/ScreenSpace/MeanFilter");
    edgeFilterShader = loadShaderProgram("Shaders/SoftShadow/ScreenSpace/EdgeFilter");
    quadTreeReprojectionShader = loadShaderProgram("Shaders/SoftShadow/QuadTree/Reprojection");
    quadTreeEvaluationShader = loadShaderProgram("Shaders/SoftShadow/QuadTree/Evaluation");
    revectorizationBasedQuadTreeReprojectionShader =
        loadShaderProgram("Shaders/SoftShadow/QuadTree/RevectorizationBasedReprojection");
    plausibleSoftShadowShader = loadShaderProgram("Shaders/SoftShadow/SoftShadow/PlausibleSoftShadow");
    rbssmShader = loadShaderProgram("Shaders/SoftShadow/SoftShadow/RBSSM");
    accurateSoftShadowShader = loadShaderProgram("Shaders/SoftShadow/SoftShadow/AccurateSoftShadow");
    revectorizationBasedAccurateSoftShadowShader =
        loadShaderProgram("Shaders/SoftShadow/SoftShadow/RevectorizationBasedAccurateSoftShadow");

    initialized = true;
}

void SoftShadowRenderer::ensureAccurateSoftShadowResources(AppContext &ctx, bool needDiscontinuityArray) {
    if (!depthShadowMapArrayAllocated) {
        ctx.textureViewer.createDepthComponentTextureArray(textureArray[0], shadowMapWidth, shadowMapHeight, 289);
        depthShadowMapArrayAllocated = true;
    }
    if (needDiscontinuityArray && !discontinuityMapArrayAllocated) {
        ctx.textureViewer.createRGBATextureArray(textureArray[1], ctx.windowWidth, ctx.windowHeight, 289);
        discontinuityMapArrayAllocated = true;
    }
}

#ifdef RTS_HAS_CUDA
void SoftShadowRenderer::ensureCudaInitialized(AppContext &ctx) {
    if (cudaInitialized) {
        return;
    }

    ctx.ensureCudaPbaInitialized();
    cudaGraphicsGLRegisterImage(&cudaResources[0], textures[slotIndex(SoftTextureSlot::CUDA_MAP_COLOR)], GL_TEXTURE_2D,
                                0);
    cudaGraphicsGLRegisterImage(&cudaResources[1], textures[slotIndex(SoftTextureSlot::CUDA_POSITION_MAP_COLOR)],
                                GL_TEXTURE_2D, 0);
    cudaInitialized = true;
}
#endif

void SoftShadowRenderer::selectTechnique(AppContext &ctx, SoftShadowTechnique technique) {
    ensureLightSourcesCreated(ctx);
    ctx.resetAllShadowParams();

    ShadowParams &params = ctx.shadowParams;
    params.SAT = false;
    params.shadowMapWidth = shadowMapWidth;
    params.shadowMapHeight = shadowMapHeight;
    params.windowWidth = ctx.windowWidth;
    params.windowHeight = ctx.windowHeight;
    params.shadowIntensity = ctx.shadowIntensity;
    params.blockerSearchSize = ctx.blockerSearchSize;
    params.kernelSize = 7;
    params.lightSourceRadius = lightSource->getSize() / 2;
    params.blockerThreshold = 0.0075f;
    params.filterThreshold = 1.0f;
    params.maxSearch = 16;
    params.depthThreshold = ctx.sceneLoader->getDepthThreshold();
    params.HSMAlpha = ctx.sceneLoader->getHSMAlpha();
    params.HSMBeta = ctx.sceneLoader->getHSMBeta();

    using enum SoftShadowTechnique;
    switch (technique) {
    case PCSS:
        params.PCSS = true;
        params.SAT = false;
        params.kernelSize = 15;
        break;
    case SAVSM:
        params.SAVSM = true;
        break;
    case VSSM:
        params.VSSM = true;
        params.useHierarchicalShadowMap = true;
        break;
    case ESSM:
        params.ESSM = true;
        break;
    case MSSM:
        params.MSSM = true;
        break;
    case RBSSM:
        params.RBSSM = true;
        params.useHierarchicalShadowMap = true;
        params.kernelSize = 7;
        break;
    case EDTSSM:
        params.EDTSSM = true;
        params.useHierarchicalShadowMap = false;
        params.kernelSize = 15;
        break;
    case SSPCSS:
        params.SSPCSS = true;
        break;
    case SSABSS:
        params.SSABSS = true;
        params.kernelSize = 23;
        break;
    case SSSM:
        params.SSSM = true;
        break;
    case SSRBSSM:
        params.SSRBSSM = true;
        params.useHierarchicalShadowMap = true;
        params.kernelSize = 23;
        break;
    case SSEDTSSM:
        params.SSEDTSSM = true;
        break;
    case MonteCarlo:
        params.monteCarlo = true;
        params.numberOfSamples = uniformSampledLightSource->getNumberOfPointLights();
        std::ranges::fill_n(params.accFactor.begin(), params.numberOfSamples, 1.0f);
        break;
    case AdaptiveSampling:
        params.adaptiveSampling = true;
        break;
    case RBAdaptiveSampling:
        params.adaptiveSampling = true;
        params.revectorizationBasedAdaptiveSampling = true;
        params.adaptiveSamplingLowerAccuracy = true;
        params.RPCF = false;
        break;
    }
}

void SoftShadowRenderer::updateLight(AppContext &ctx) {
    const glm::vec3 baseLightEye = ctx.sceneLoader->getLightPosition() + ctx.lightTranslationVector;

    lightSource->setEye(baseLightEye);
    uniformSampledLightSource->setEye(baseLightEye);
    quadTreeLightSource->setEye(baseLightEye);

    if (ctx.animationOn) {
        const glm::mat3 rot = glm::mat3(glm::rotate(ctx.animation / 10.0f, glm::vec3(0.0f, 1.0f, 0.0f)));
        lightSource->setEye(rot * lightSource->getEye());
        uniformSampledLightSource->setEye(rot * uniformSampledLightSource->getEye());
        quadTreeLightSource->setEye(rot * quadTreeLightSource->getEye());
    }
}

void SoftShadowRenderer::displaySceneFromLightPOV(AppContext &ctx) {
    glViewport(0, 0, shadowMapWidth, shadowMapHeight);

    const ShadowParams &params = ctx.shadowParams;
    if (!params.monteCarlo && !params.adaptiveSampling) {
        updateLight(ctx);
    }

    if (params.SAVSM || params.VSSM || params.MSSM) {
        glUseProgram(momentShader);
        ctx.geometryViewer.setShaderProg(momentShader);
        ctx.geometryViewer.configureMoments(params);
        ctx.geometryViewer.configureLinearization();
    } else if (params.ESSM) {
        glUseProgram(exponentialShader);
        ctx.geometryViewer.setShaderProg(exponentialShader);
        ctx.geometryViewer.configureLinearization();
    } else {
        glUseProgram(ctx.commonSceneShader);
        ctx.geometryViewer.setShaderProg(ctx.commonSceneShader);
    }

    glPolygonOffset(4.0f, 20.0f);
    glEnable(GL_POLYGON_OFFSET_FILL);

    ctx.geometryViewer.setEye(lightSource->getEye());
    ctx.geometryViewer.setLook(lightSource->getAt());
    ctx.geometryViewer.setUp(lightSource->getUp());
    ctx.geometryViewer.configureAmbient(shadowMapWidth, shadowMapHeight);
    ctx.geometryViewer.setIsCameraViewpoint(false);

    const glm::mat4 projection = ctx.geometryViewer.getProjectionMatrix();
    const glm::mat4 view = ctx.geometryViewer.getViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(ctx.geometryViewer.getModelMatrix());

    lightMVP = projection * view * model;

    ctx.drawSceneMesh(lightSource->getEye());
    glUseProgram(0);
}

void SoftShadowRenderer::displaySceneFromCameraPOV(AppContext &ctx, GLuint shader) {
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    updateLight(ctx);
    lightSource->setEye(glm::mat3(glm::rotate(180.0f, glm::vec3(0.0f, 1.0f, 0.0f))) * lightSource->getEye());

    ShadowParams &params = ctx.shadowParams;
    glUseProgram(shader);
    ctx.geometryViewer.setShaderProg(shader);
    params.shadowMap = textures[slotIndex(SoftTextureSlot::SHADOW_MAP_DEPTH)];
    if (params.SAVSM || params.VSSM || params.ESSM || params.MSSM) {
        params.SATShadowMap = params.SAT ? textures[slotIndex(SoftTextureSlot::SAT_SHADOW_MAP_COLOR)]
                                         : textures[slotIndex(SoftTextureSlot::SHADOW_MAP_COLOR)];
    } else {
        params.softShadowMap = textures[slotIndex(SoftTextureSlot::SOFT_SHADOW_MAP_COLOR)];
    }
    if (params.useHierarchicalShadowMap) {
        params.hierarchicalShadowMap = textures[slotIndex(SoftTextureSlot::HIERARCHICAL_SHADOW_MAP_COLOR)];
    }

    params.lightMVP = lightMVP;
    params.renderFromCamera = true;
    params.renderFromGBuffer = params.softShadowMap != 0;
    ctx.geometryViewer.setEye(ctx.cameraEye);
    ctx.geometryViewer.setLook(ctx.cameraAt);
    ctx.geometryViewer.setUp(ctx.cameraUp);
    ctx.geometryViewer.configureAmbient(ctx.windowWidth, ctx.windowHeight);
    ctx.geometryViewer.configureShadow(params);
    ctx.geometryViewer.setIsCameraViewpoint(true);

    ctx.drawSceneMesh(lightSource->getEye());
    glUseProgram(0);
}

void SoftShadowRenderer::displaySceneFromGBuffer(AppContext &ctx, GLuint shader) {
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    ShadowParams &params = ctx.shadowParams;
    if (!params.adaptiveSampling || adaptiveSamplingFinalRendering) {
        updateLight(ctx);
        lightSource->setEye(glm::mat3(glm::rotate(180.0f, glm::vec3(0.0f, 1.0f, 0.0f))) * lightSource->getEye());
    }

    glUseProgram(shader);
    ctx.geometryViewer.setShaderProg(shader);
    ctx.textureViewer.setShaderProg(shader);

    params.shadowMap = textures[slotIndex(SoftTextureSlot::SHADOW_MAP_DEPTH)];
    params.softShadowMap = textures[slotIndex(SoftTextureSlot::SOFT_SHADOW_MAP_COLOR)];
    params.vertexMap = textures[slotIndex(SoftTextureSlot::VERTEX_MAP_COLOR)];
    params.normalMap = textures[slotIndex(SoftTextureSlot::NORMAL_MAP_COLOR)];
    params.colorMap = textures[slotIndex(SoftTextureSlot::TEXTURE_MAP_COLOR)];
    params.lightMVP = lightMVP;
    if (params.useHardShadowMap) {
        params.hardShadowMap = textures[slotIndex(SoftTextureSlot::HARD_SHADOW_MAP_COLOR)];
    }
    if (params.usePartialAverageBlockerDepthMap) {
        params.hardShadowMap = textures[slotIndex(SoftTextureSlot::PARTIAL_BLOCKER_SEARCH_MAP_COLOR)];
    }
    if (params.useHierarchicalShadowMap) {
        params.hierarchicalShadowMap = textures[slotIndex(SoftTextureSlot::HIERARCHICAL_SHADOW_MAP_COLOR)];
    }
    if (params.SAVSM || params.VSSM || params.ESSM || params.MSSM) {
        params.SATShadowMap = params.SAT ? textures[slotIndex(SoftTextureSlot::SAT_SHADOW_MAP_COLOR)]
                                         : textures[slotIndex(SoftTextureSlot::SHADOW_MAP_COLOR)];
    }
    if (params.SSPCSS || params.SSABSS || params.SSSM || params.SSRBSSM) {
        ctx.textureViewer.configureSeparableFilter(bilateralFilter->getKernel(), false, false,
                                                   bilateralFilter->getSigmaSpace(), bilateralFilter->getSigmaColor());
    }
    if (params.monteCarlo || params.adaptiveSampling) {
        params.shadowMapArray = textureArray[0];
    }
    if (params.revectorizationBasedAdaptiveSampling) {
        params.discontinuityMapArray = textureArray[1];
        params.visibilityMap = textures[slotIndex(SoftTextureSlot::VISIBILITY_MAP_COLOR)];
    }

    params.renderFromCamera = false;
    params.renderFromGBuffer = true;

    ctx.geometryViewer.setEye(ctx.cameraEye);
    ctx.geometryViewer.setLook(ctx.cameraAt);
    ctx.geometryViewer.setUp(ctx.cameraUp);
    ctx.geometryViewer.configureAmbient(ctx.windowWidth, ctx.windowHeight);
    ctx.geometryViewer.configureShadow(params);
    ctx.geometryViewer.setIsCameraViewpoint(true);

    const glm::mat4 model = ctx.applySceneTransform(ctx.geometryViewer.getModelMatrix());
    ctx.geometryViewer.setModelMatrix(model);
    ctx.geometryViewer.configurePhong(lightSource->getEye(), ctx.cameraEye);
    ctx.textureViewer.drawTextureQuad();
    glUseProgram(0);
}

std::array<int, 4> SoftShadowRenderer::computeChildIndices(int level, int nodeIndex) const {
    const int div = powerOfTwo(level);
    const int x = nodeIndex % div;
    const int y = nodeIndex / div;
    const int baseIndex = 2 * x + powerOfTwo(level + 2) * y;
    const int rowStride = powerOfTwo(level + 1);
    return {baseIndex, baseIndex + 1, baseIndex + rowStride, baseIndex + rowStride + 1};
}

bool SoftShadowRenderer::evaluateSubAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex) {
    ShadowParams &params = ctx.shadowParams;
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

        lightSource->setEye(quadTree.getEye(index));
        lightSource->setAt(quadTree.getAt(index));

        quadTreeHash[x][y] = quadTreeShadowMapSamples;
        params.localQuadTreeHash[static_cast<size_t>(index)] = quadTreeShadowMapSamples;

        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::TEMP_SHADOW_FRAMEBUFFER)]);
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, textureArray[0], 0, quadTreeShadowMapSamples);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                               textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_COLOR)], 0);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromLightPOV(ctx);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        if (params.revectorizationBasedAdaptiveSampling) {
            glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::HARD_SHADOW_FRAMEBUFFER)]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                                   textures[slotIndex(SoftTextureSlot::HARD_SHADOW_MAP_DEPTH)], 0);
            glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, textureArray[1], 0,
                                      quadTreeShadowMapSamples);

            params.currentShadowMapSample = quadTreeShadowMapSamples;
            params.revectorizationBasedQuadTreeEvaluation = false;
            const bool prevQuadTreeEvaluation = std::exchange(params.quadTreeEvaluation, false);

            glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            displaySceneFromGBuffer(ctx, discontinuityShader);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            params.quadTreeEvaluation = prevQuadTreeEvaluation;
        }

        params.lightMVPs[static_cast<size_t>(quadTreeShadowMapSamples)] = lightMVP;
        quadTreeShadowMapSamples++;
    }
    glFinish();

    lightSource->setEye(quadTree.getEye());
    lightSource->setAt(quadTree.getAt());

    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);

    if (params.revectorizationBasedAdaptiveSampling) {
        params.revectorizationBasedQuadTreeEvaluation = true;
        params.quadTreeLevel = level;
    }

    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::QUAD_TREE_REPROJECTION_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (params.revectorizationBasedQuadTreeEvaluation) {
        displaySceneFromGBuffer(ctx, revectorizationBasedQuadTreeReprojectionShader);
    } else {
        displaySceneFromGBuffer(ctx, quadTreeReprojectionShader);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glFinish();

    if (params.revectorizationBasedAdaptiveSampling) {
        ctx.textureViewer.setShaderProg(copyImageShader);
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::VISIBILITY_FRAMEBUFFER)]);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
        ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::TEMP_VISIBILITY_MAP_COLOR)],
                                              ctx.windowWidth, ctx.windowHeight);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glFinish();
        params.revectorizationBasedQuadTreeEvaluation = false;
    }

    const int div = computeEvaluationDivisor(level, params.revectorizationBasedAdaptiveSampling, params.RPCF,
                                             params.adaptiveSamplingLowerAccuracy);

    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glBeginQuery(GL_SAMPLES_PASSED, queryObject);
    ctx.textureViewer.setShaderProg(quadTreeEvaluationShader);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth / div, ctx.windowHeight / div);
    ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::QUAD_TREE_REPROJECTION_COLOR)],
                                          ctx.windowWidth / div, ctx.windowHeight / div);
    glEndQuery(GL_SAMPLES_PASSED);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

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

    if (ctx.shadowParams.revectorizationBasedAdaptiveSampling && temporalCoherency) {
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

        lightSource->setEye(quadTree.getEye(sample));
        lightSource->setAt(quadTree.getAt(sample));

        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::TEMP_SHADOW_FRAMEBUFFER)]);
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, textureArray[0], 0, quadTreeShadowMapSamples);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                               textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_COLOR)], 0);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromLightPOV(ctx);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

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
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::HIERARCHICAL_SHADOW_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::HIERARCHICAL_SHADOW_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::HIERARCHICAL_SHADOW_MAP_COLOR)], 0);
    ctx.textureViewer.setShaderProg(prepareMinMaxShader);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, shadowMapWidth, shadowMapHeight);
    glUseProgram(prepareMinMaxShader);
    glUniform1f(glGetUniformLocation(prepareMinMaxShader, "HSMAlpha"), ctx.shadowParams.HSMAlpha);
    glUniform1f(glGetUniformLocation(prepareMinMaxShader, "HSMBeta"), ctx.shadowParams.HSMBeta);
    ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::SHADOW_MAP_DEPTH)], shadowMapWidth,
                                          shadowMapHeight);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    const int m = floorLog2(shadowMapWidth);
    for (int iteration = 1; iteration < m; iteration++) {
        const int factor = powerOfTwo(iteration);

        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::TEMP_SHADOW_FRAMEBUFFER)]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                               textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_DEPTH)], 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                               textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_COLOR)], iteration);
        ctx.textureViewer.setShaderProg(minMaxShader);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, shadowMapWidth / factor, shadowMapHeight / factor);
        glUseProgram(minMaxShader);
        glUniform1i(glGetUniformLocation(minMaxShader, "iteration"), iteration);
        ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::HIERARCHICAL_SHADOW_MAP_COLOR)],
                                              shadowMapWidth / factor, shadowMapHeight / factor);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::HIERARCHICAL_SHADOW_FRAMEBUFFER)]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                               textures[slotIndex(SoftTextureSlot::HIERARCHICAL_SHADOW_MAP_DEPTH)], 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                               textures[slotIndex(SoftTextureSlot::HIERARCHICAL_SHADOW_MAP_COLOR)], iteration);
        ctx.textureViewer.setShaderProg(copyImageShader);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, shadowMapWidth / factor, shadowMapHeight / factor);
        ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_COLOR)],
                                              shadowMapWidth / factor, shadowMapHeight / factor);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::TEMP_SHADOW_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_COLOR)], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void SoftShadowRenderer::renderMonteCarlo(AppContext &ctx) {
    ensureAccurateSoftShadowResources(ctx, false);

    ctx.textureViewer.setShaderProg(clearImageShader);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SOFT_SHADOW_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::SHADOW_MAP_COLOR)], ctx.windowWidth,
                                          ctx.windowHeight);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    updateLight(ctx);
    lightSource->setEye(uniformSampledLightSource->getEye());
    lightSource->setAt(uniformSampledLightSource->getAt());

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::GBUFFER_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromCameraPOV(ctx, ctx.commonGBufferShader);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    int pointLightSample = 0;
    while (pointLightSample < uniformSampledLightSource->getNumberOfPointLights()) {
        lightSource->setEye(uniformSampledLightSource->getEye(pointLightSample));
        lightSource->setAt(uniformSampledLightSource->getAt(pointLightSample));

        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::TEMP_SHADOW_FRAMEBUFFER)]);
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, textureArray[0], 0, pointLightSample);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                               textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_COLOR)], 0);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromLightPOV(ctx);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        ctx.shadowParams.lightMVPs[static_cast<size_t>(pointLightSample)] = lightMVP;
        pointLightSample++;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::TEMP_SHADOW_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_COLOR)], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    lightSource->setEye(uniformSampledLightSource->getEye());
    lightSource->setAt(uniformSampledLightSource->getAt());

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SOFT_SHADOW_FRAMEBUFFER)]);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromGBuffer(ctx, accurateSoftShadowShader);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glFinish();
}

void SoftShadowRenderer::renderAdaptiveLightSourceSampling(AppContext &ctx) {
    ShadowParams &params = ctx.shadowParams;
    ensureAccurateSoftShadowResources(ctx, params.revectorizationBasedAdaptiveSampling);

    ctx.textureViewer.setShaderProg(clearImageShader);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SOFT_SHADOW_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::SHADOW_MAP_COLOR)], ctx.windowWidth,
                                          ctx.windowHeight);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    updateLight(ctx);
    if (!(params.revectorizationBasedAdaptiveSampling && temporalCoherency && !firstFrame)) {
        quadTreeLightSource->buildFirstLevel();
        firstFrame = false;
    } else {
        quadTreeLightSource->updateReferenceSamples(quadTreeLightSource->getEye(), quadTreeLightSource->getAt());
    }

    lightSource->setEye(quadTreeLightSource->getEye());
    lightSource->setAt(quadTreeLightSource->getAt());

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::GBUFFER_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromCameraPOV(ctx, ctx.commonGBufferShader);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    std::ranges::fill(quadTreeShadowMapIndices | std::views::join, false);
    std::ranges::fill(quadTreeHash | std::views::join, -1);

    quadTreeShadowMapSamples = 0;
    params.quadTreeEvaluation = true;
    evaluateAreaLightSource(ctx, *quadTreeLightSource, quadTreeLightSource->getLevel());
    params.quadTreeEvaluation = false;

    renderAreaLightSource(ctx, *quadTreeLightSource, quadTreeLightSource->getLevel());

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::TEMP_SHADOW_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_COLOR)], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::HARD_SHADOW_FRAMEBUFFER)]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::HARD_SHADOW_MAP_DEPTH)], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[slotIndex(SoftTextureSlot::HARD_SHADOW_MAP_COLOR)], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    lightSource->setEye(quadTreeLightSource->getEye());
    lightSource->setAt(quadTreeLightSource->getAt());

    params.numberOfSamples = quadTreeShadowMapSamples;
    adaptiveSamplingFinalRendering = true;
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SOFT_SHADOW_FRAMEBUFFER)]);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (params.revectorizationBasedAdaptiveSampling) {
        params.revectorizationBasedQuadTreeEvaluation = true;
        displaySceneFromGBuffer(ctx, revectorizationBasedAccurateSoftShadowShader);
        params.revectorizationBasedQuadTreeEvaluation = false;
    } else {
        displaySceneFromGBuffer(ctx, accurateSoftShadowShader);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    adaptiveSamplingFinalRendering = false;
    glFinish();

    if (params.revectorizationBasedAdaptiveSampling) {
        if (params.RPCF && quadTreeShadowMapSamples <= 9) {
            params.RPCF = false;
        } else if (!params.RPCF && quadTreeShadowMapSamples >= 81) {
            params.RPCF = true;
        }
    }

    if (!(params.revectorizationBasedAdaptiveSampling && temporalCoherency)) {
        quadTreeLightSource = std::make_unique<QuadTreeLightSource>(*lightSource);
    }
}

#ifdef RTS_HAS_CUDA
void SoftShadowRenderer::computeEDT(AppContext &ctx) {
    ensureCudaInitialized(ctx);

    const ShadowParams &params = ctx.shadowParams;
    pbaCudaBindTexture(cudaResources.data());
    pba2DSoftShadowVoronoiDiagram(16, 16, 16, params.shadowIntensity);
    pbaCudaUnbindTexture(cudaResources.data());

    ctx.textureViewer.setShaderProg(meanFilterShader);
    ctx.geometryViewer.setShaderProg(meanFilterShader);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::HARD_SHADOW_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.configureSeparableFilter(params.kernelSize, true, false, params.shadowIntensity);
    ctx.geometryViewer.configurePhong(lightSource->getEye(), ctx.cameraEye);
    ctx.geometryViewer.configureGBuffer(params);
    ctx.geometryViewer.configureLinearization();
    ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::CUDA_MAP_COLOR)], ctx.windowWidth,
                                          ctx.windowHeight);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SOFT_SHADOW_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.configureSeparableFilter(params.kernelSize, false, true, params.shadowIntensity);
    ctx.geometryViewer.configurePhong(lightSource->getEye(), ctx.cameraEye);
    ctx.geometryViewer.configureGBuffer(params);
    ctx.geometryViewer.configureLinearization();
    ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::HARD_SHADOW_MAP_COLOR)], ctx.windowWidth,
                                          ctx.windowHeight);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}
#endif

void SoftShadowRenderer::renderSoftShadows(AppContext &ctx) {
    const ShadowParams &params = ctx.shadowParams;

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::GBUFFER_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromCameraPOV(ctx, ctx.commonGBufferShader);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SHADOW_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromLightPOV(ctx);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindTexture(GL_TEXTURE_2D, textures[slotIndex(SoftTextureSlot::SHADOW_MAP_COLOR)]);
    glGenerateMipmap(GL_TEXTURE_2D);

    if (params.SAT) {
        const int m = floorLog2(shadowMapWidth);
        for (int iteration = 0; iteration < m; iteration++) {
            glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::TEMP_SHADOW_FRAMEBUFFER)]);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            glViewport(0, 0, shadowMapWidth, shadowMapHeight);
            ctx.textureViewer.setShaderProg(satHorizontalPassShader);
            glUseProgram(satHorizontalPassShader);
            glUniform1i(glGetUniformLocation(satHorizontalPassShader, "iteration"), iteration);
            if (iteration == 0) {
                ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::SHADOW_MAP_COLOR)],
                                                      shadowMapWidth, shadowMapHeight);
            } else {
                ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::SAT_SHADOW_MAP_COLOR)],
                                                      shadowMapWidth, shadowMapHeight);
            }
            glBindFramebuffer(GL_FRAMEBUFFER, 0);

            glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SAT_SHADOW_FRAMEBUFFER)]);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            glViewport(0, 0, shadowMapWidth, shadowMapHeight);
            ctx.textureViewer.setShaderProg(satVerticalPassShader);
            glUseProgram(satVerticalPassShader);
            glUniform1i(glGetUniformLocation(satVerticalPassShader, "iteration"), iteration);
            ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::TEMP_SHADOW_MAP_COLOR)],
                                                  shadowMapWidth, shadowMapHeight);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
        }
    }

    if (params.useHierarchicalShadowMap) {
        renderHSM(ctx);
    }

    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);

    if (params.EDTSSM) {
#ifdef RTS_HAS_CUDA
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SOFT_SHADOW_FRAMEBUFFER)]);
        displaySceneFromGBuffer(ctx, smsrShader);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        ctx.textureViewer.setShaderProg(edgeFilterShader);
        ctx.geometryViewer.setShaderProg(edgeFilterShader);
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::CUDA_FRAMEBUFFER)]);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
        ctx.textureViewer.configureSeparableFilter(1, false, false, params.shadowIntensity);
        ctx.geometryViewer.configurePhong(lightSource->getEye(), ctx.cameraEye);
        ctx.geometryViewer.configureGBuffer(params);
        ctx.geometryViewer.configureShadow(params);
        ctx.geometryViewer.configureLinearization();
        ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::SOFT_SHADOW_MAP_COLOR)],
                                              ctx.windowWidth, ctx.windowHeight);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        computeEDT(ctx);
#endif
    } else {
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SOFT_SHADOW_FRAMEBUFFER)]);
        glBeginQuery(GL_SAMPLES_PASSED, queryObject);
        if (params.RBSSM) {
            displaySceneFromGBuffer(ctx, rbssmShader);
        } else {
            displaySceneFromGBuffer(ctx, plausibleSoftShadowShader);
        }
        glEndQuery(GL_SAMPLES_PASSED);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        GLuint output = 0;
        glGetQueryObjectuiv(queryObject, GL_QUERY_RESULT, &output);
    }
}

void SoftShadowRenderer::renderScreenSpaceSoftShadows(AppContext &ctx) {
    ShadowParams &params = ctx.shadowParams;

    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    ctx.textureViewer.setShaderProg(clearImageShader);
    ctx.textureViewer.drawTextureOnShader(textures[slotIndex(SoftTextureSlot::SHADOW_MAP_COLOR)], shadowMapWidth,
                                          shadowMapHeight);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::GBUFFER_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromCameraPOV(ctx, ctx.commonGBufferShader);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SHADOW_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromLightPOV(ctx);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    if (params.useHierarchicalShadowMap) {
        renderHSM(ctx);
    }

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::HARD_SHADOW_FRAMEBUFFER)]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (params.SSRBSSM) {
        displaySceneFromGBuffer(ctx, rsmssShader);
    } else if (params.SSEDTSSM) {
        displaySceneFromGBuffer(ctx, smsrShader);
    } else {
        displaySceneFromGBuffer(ctx, hardShadowShader);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    if (params.SSEDTSSM) {
#ifdef RTS_HAS_CUDA
        params.useHardShadowMap = true;
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::CUDA_FRAMEBUFFER)]);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromGBuffer(ctx, screenSpacePenumbraSizeEstimationShader);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        params.useHardShadowMap = false;

        computeEDT(ctx);
#endif
    } else {
        if (params.SSPCSS || params.SSSM) {
            params.useHardShadowMap = true;
            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            glBindFramebuffer(GL_FRAMEBUFFER,
                              frameBuffer[slotIndex(SoftFramebufferSlot::PARTIAL_BLOCKER_SEARCH_MAP_FRAMEBUFFER)]);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            displaySceneFromGBuffer(ctx, partialBlockerSearchShader);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            params.useHardShadowMap = false;
        }

        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        if (params.SSPCSS || params.SSSM) {
            params.usePartialAverageBlockerDepthMap = true;
            glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::HARD_SHADOW_FRAMEBUFFER)]);
        } else {
            params.useHardShadowMap = true;
            glBindFramebuffer(GL_FRAMEBUFFER,
                              frameBuffer[slotIndex(SoftFramebufferSlot::PARTIAL_BLOCKER_SEARCH_MAP_FRAMEBUFFER)]);
        }
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromGBuffer(ctx, partialShadowFilteringShader);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        if (params.SSPCSS || params.SSSM) {
            params.usePartialAverageBlockerDepthMap = false;
        } else {
            params.useHardShadowMap = false;
        }

        if (params.SSPCSS || params.SSSM) {
            params.useHardShadowMap = true;
        } else {
            params.usePartialAverageBlockerDepthMap = true;
        }
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[slotIndex(SoftFramebufferSlot::SOFT_SHADOW_FRAMEBUFFER)]);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromGBuffer(ctx, screenSpaceSoftShadowShader);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        if (params.SSPCSS || params.SSSM) {
            params.useHardShadowMap = false;
        } else {
            params.usePartialAverageBlockerDepthMap = false;
        }
    }

    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);
}

void SoftShadowRenderer::deferredShading(AppContext &ctx) {
    ctx.shadowParams.useSoftShadowMap = true;
    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    displaySceneFromGBuffer(ctx, ctx.commonPhongShadingShader);
    ctx.shadowParams.useSoftShadowMap = false;
}

void SoftShadowRenderer::render(AppContext &ctx) {
    ensureInitialized(ctx);

    ShadowParams &params = ctx.shadowParams;
    params.shadowIntensity = ctx.shadowIntensity;
    params.blockerSearchSize = ctx.blockerSearchSize;
    params.windowWidth = ctx.windowWidth;
    params.windowHeight = ctx.windowHeight;

    if (params.monteCarlo) {
        renderMonteCarlo(ctx);
    } else if (params.adaptiveSampling) {
        renderAdaptiveLightSourceSampling(ctx);
    } else if (params.SSPCSS || params.SSABSS || params.SSSM || params.SSRBSSM || params.SSEDTSSM) {
        renderScreenSpaceSoftShadows(ctx);
    } else {
        renderSoftShadows(ctx);
    }

    deferredShading(ctx);
}

void SoftShadowRenderer::setAdaptiveSamplingLowerAccuracy(AppContext &ctx) {
    ctx.shadowParams.adaptiveSamplingLowerAccuracy = true;
}

void SoftShadowRenderer::toggleSAT(AppContext &ctx) {
    ctx.shadowParams.SAT = !ctx.shadowParams.SAT;
}

void SoftShadowRenderer::adjustKernelSize(AppContext &ctx, int delta) {
    if (const int nextSize = ctx.shadowParams.kernelSize + delta; nextSize >= 1) {
        ctx.shadowParams.kernelSize = nextSize;
    }
}

glm::vec3 SoftShadowRenderer::getLightEye(const AppContext &ctx) const {
    return lightSource ? lightSource->getEye() : ctx.computeLightPosition();
}

glm::vec3 SoftShadowRenderer::getLightAt(const AppContext &ctx) const {
    return lightSource ? lightSource->getAt() : ctx.lightAt;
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
        deleteShaderPrograms(clearImageShader, copyImageShader, hardShadowShader, rsmssShader, smsrShader,
                             discontinuityShader, momentShader, exponentialShader, satHorizontalPassShader,
                             satVerticalPassShader, prepareMinMaxShader, minMaxShader, partialBlockerSearchShader,
                             partialShadowFilteringShader, screenSpacePenumbraSizeEstimationShader,
                             screenSpaceSoftShadowShader, meanFilterShader, edgeFilterShader,
                             quadTreeReprojectionShader, quadTreeEvaluationShader,
                             revectorizationBasedQuadTreeReprojectionShader, plausibleSoftShadowShader, rbssmShader,
                             accurateSoftShadowShader, revectorizationBasedAccurateSoftShadowShader);
        deleteGLHandles(textureArray, glDeleteTextures);
        deleteGLHandles(textures, glDeleteTextures);
        deleteGLHandles(frameBuffer, glDeleteFramebuffers);
        if (queryObject != 0) {
            const GLuint released = std::exchange(queryObject, 0u);
            glDeleteQueries(1, &released);
        }
        bilateralFilter.reset();
    }

    quadTreeLightSource.reset();
    uniformSampledLightSource.reset();
    lightSource.reset();
    depthShadowMapArrayAllocated = false;
    discontinuityMapArrayAllocated = false;
}
