#include "Apps/SoftShadowRenderer.h"

#include <cmath>
#include <stdio.h>
#include "Viewers/shader.h"
#ifdef RTS_HAS_CUDA
#include "EDT/pba2D.h"
#endif

namespace {

enum SoftTextureSlot : std::uint8_t {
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

enum SoftFramebufferSlot : std::uint8_t {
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

} // namespace

void SoftShadowRenderer::ensureLightSourcesCreated(AppContext &ctx) {
    if (lightSource != nullptr) {
        return;
    }

    lightSource = new LightSource();
    lightSource->setAt(glm::vec3(ctx.sceneLoader->getLightAt()[0], ctx.sceneLoader->getLightAt()[1],
                                 ctx.sceneLoader->getLightAt()[2]));
    lightSource->setUp(glm::vec3(0.0f, 0.0f, 1.0f));
    lightSource->setSize(16.0f);

    uniformSampledLightSource = new UniformSampledLightSource(lightSource, 289.0f);
    quadTreeLightSource = new QuadTreeLightSource(lightSource);
}

void SoftShadowRenderer::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    ensureLightSourcesCreated(ctx);

    glGenTextures(2, textureArray);
    glGenTextures(30, textures);
    glGenFramebuffers(20, frameBuffer);
    glGenQueries(1, queryObject);

    bilateralFilter = new Filter();
    bilateralFilter->buildBilateralKernel(ctx.shadowParams.kernelSize > 0 ? ctx.shadowParams.kernelSize : 15);
    bilateralFilter->setSigmaColor(1.0f);
    bilateralFilter->setSigmaSpace(0.001f);

    // 289-layer texture arrays for accurate soft shadows are allocated lazily on first use.
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, SHADOW_MAP_COLOR, shadowMapWidth,
                                      shadowMapHeight);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, TEMP_SHADOW_MAP_COLOR, shadowMapWidth,
                                      shadowMapHeight);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, SAT_SHADOW_MAP_COLOR, shadowMapWidth,
                                      shadowMapHeight);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, HIERARCHICAL_SHADOW_MAP_COLOR,
                                      shadowMapWidth, shadowMapHeight);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, SOFT_SHADOW_MAP_COLOR, ctx.windowWidth,
                                      ctx.windowHeight);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, HARD_SHADOW_MAP_COLOR, ctx.windowWidth,
                                      ctx.windowHeight, GL_NEAREST_MIPMAP_NEAREST);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, VERTEX_MAP_COLOR, ctx.windowWidth,
                                      ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, NORMAL_MAP_COLOR, ctx.windowWidth,
                                      ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, TEXTURE_MAP_COLOR, ctx.windowWidth,
                                      ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, PARTIAL_BLOCKER_SEARCH_MAP_COLOR,
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, QUAD_TREE_REPROJECTION_COLOR,
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, TEMP_VISIBILITY_MAP_COLOR,
                                      ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, VISIBILITY_MAP_COLOR, ctx.windowWidth,
                                      ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, CUDA_MAP_COLOR, ctx.windowWidth,
                                      ctx.windowHeight, GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(static_cast<float *>(nullptr), textures, CUDA_POSITION_MAP_COLOR, ctx.windowWidth,
                                      ctx.windowHeight, GL_NEAREST);

    ctx.textureViewer.loadDepthComponentTexture(nullptr, textures, SHADOW_MAP_DEPTH, shadowMapWidth, shadowMapHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullptr, textures, TEMP_SHADOW_MAP_DEPTH, shadowMapWidth,
                                                shadowMapHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullptr, textures, SAT_SHADOW_MAP_DEPTH, shadowMapWidth,
                                                shadowMapHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullptr, textures, HIERARCHICAL_SHADOW_MAP_DEPTH, shadowMapWidth,
                                                shadowMapHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullptr, textures, SOFT_SHADOW_MAP_DEPTH, ctx.windowWidth,
                                                ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullptr, textures, HARD_SHADOW_MAP_DEPTH, ctx.windowWidth,
                                                ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullptr, textures, GBUFFER_MAP_DEPTH, ctx.windowWidth,
                                                ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullptr, textures, PARTIAL_BLOCKER_SEARCH_MAP_DEPTH, ctx.windowWidth,
                                                ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullptr, textures, QUAD_TREE_REPROJECTION_DEPTH, ctx.windowWidth,
                                                ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullptr, textures, VISIBILITY_MAP_DEPTH, ctx.windowWidth,
                                                ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullptr, textures, CUDA_MAP_DEPTH, ctx.windowWidth, ctx.windowHeight);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[SHADOW_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[SHADOW_MAP_COLOR], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SAT_SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[SAT_SHADOW_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[SAT_SHADOW_MAP_COLOR], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[SOFT_SHADOW_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[SOFT_SHADOW_MAP_COLOR], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[HARD_SHADOW_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[HARD_SHADOW_MAP_COLOR], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    GLenum bufs[3] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2};
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[GBUFFER_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[VERTEX_MAP_COLOR], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[NORMAL_MAP_COLOR], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, textures[TEXTURE_MAP_COLOR], 0);
    glDrawBuffers(3, bufs);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[PARTIAL_BLOCKER_SEARCH_MAP_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           textures[PARTIAL_BLOCKER_SEARCH_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           textures[PARTIAL_BLOCKER_SEARCH_MAP_COLOR], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[QUAD_TREE_REPROJECTION_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[QUAD_TREE_REPROJECTION_DEPTH],
                           0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[QUAD_TREE_REPROJECTION_COLOR],
                           0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[TEMP_VISIBILITY_MAP_COLOR], 0);
    glDrawBuffers(2, bufs);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[VISIBILITY_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[VISIBILITY_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[VISIBILITY_MAP_COLOR], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    GLenum cudaBufferAttachments[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[CUDA_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[CUDA_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[CUDA_MAP_COLOR], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[CUDA_POSITION_MAP_COLOR], 0);
    glDrawBuffers(2, cudaBufferAttachments);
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
        ctx.textureViewer.createDepthComponentTextureArray(textureArray, 0, shadowMapWidth, shadowMapHeight, 289);
        depthShadowMapArrayAllocated = true;
    }
    if (needDiscontinuityArray && !discontinuityMapArrayAllocated) {
        ctx.textureViewer.createRGBATextureArray(textureArray, 1, ctx.windowWidth, ctx.windowHeight, 289);
        discontinuityMapArrayAllocated = true;
    }
}

#ifdef RTS_HAS_CUDA
void SoftShadowRenderer::ensureCudaInitialized(AppContext &ctx) {
    if (cudaInitialized) {
        return;
    }

    ctx.ensureCudaPbaInitialized();
    cudaGraphicsGLRegisterImage(&cudaResources[0], textures[CUDA_MAP_COLOR], GL_TEXTURE_2D, 0);
    cudaGraphicsGLRegisterImage(&cudaResources[1], textures[CUDA_POSITION_MAP_COLOR], GL_TEXTURE_2D, 0);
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
    params.lightSourceRadius = static_cast<int>(lightSource->getSize() / 2.0f);
    params.blockerThreshold = 0.0075f;
    params.filterThreshold = 1.0f;
    params.maxSearch = 16;
    params.depthThreshold = ctx.sceneLoader->getDepthThreshold();
    params.HSMAlpha = ctx.sceneLoader->getHSMAlpha();
    params.HSMBeta = ctx.sceneLoader->getHSMBeta();

    switch (technique) {
    case SoftShadowTechnique::PCSS:
        params.PCSS = true;
        params.SAT = false;
        params.kernelSize = 15;
        break;
    case SoftShadowTechnique::SAVSM:
        params.SAVSM = true;
        break;
    case SoftShadowTechnique::VSSM:
        params.VSSM = true;
        params.useHierarchicalShadowMap = true;
        break;
    case SoftShadowTechnique::ESSM:
        params.ESSM = true;
        break;
    case SoftShadowTechnique::MSSM:
        params.MSSM = true;
        break;
    case SoftShadowTechnique::RBSSM:
        params.RBSSM = true;
        params.useHierarchicalShadowMap = true;
        params.kernelSize = 7;
        break;
    case SoftShadowTechnique::EDTSSM:
        params.EDTSSM = true;
        params.useHierarchicalShadowMap = false;
        params.kernelSize = 15;
        break;
    case SoftShadowTechnique::SSPCSS:
        params.SSPCSS = true;
        break;
    case SoftShadowTechnique::SSABSS:
        params.SSABSS = true;
        params.kernelSize = 23;
        break;
    case SoftShadowTechnique::SSSM:
        params.SSSM = true;
        break;
    case SoftShadowTechnique::SSRBSSM:
        params.SSRBSSM = true;
        params.useHierarchicalShadowMap = true;
        params.kernelSize = 23;
        break;
    case SoftShadowTechnique::SSEDTSSM:
        params.SSEDTSSM = true;
        break;
    case SoftShadowTechnique::MonteCarlo:
        params.monteCarlo = true;
        params.numberOfSamples = uniformSampledLightSource->getNumberOfPointLights();
        for (int s = 0; s < params.numberOfSamples; s++) {
            params.accFactor[s] = 1.0f;
        }
        break;
    case SoftShadowTechnique::AdaptiveSampling:
        params.adaptiveSampling = true;
        break;
    case SoftShadowTechnique::RBAdaptiveSampling:
        params.adaptiveSampling = true;
        params.revectorizationBasedAdaptiveSampling = true;
        params.adaptiveSamplingLowerAccuracy = true;
        params.RPCF = false;
        break;
    }
}

void SoftShadowRenderer::updateLight(AppContext &ctx) {
    glm::vec3 baseLightEye(ctx.sceneLoader->getLightPosition()[0] + ctx.lightTranslationVector[0],
                           ctx.sceneLoader->getLightPosition()[1] + ctx.lightTranslationVector[1],
                           ctx.sceneLoader->getLightPosition()[2] + ctx.lightTranslationVector[2]);

    lightSource->setEye(baseLightEye);
    uniformSampledLightSource->setEye(baseLightEye);
    quadTreeLightSource->setEye(baseLightEye);

    if (ctx.animationOn) {
        glm::mat3 rot = glm::mat3(glm::rotate(ctx.animation / 10.0f, glm::vec3(0.0f, 1.0f, 0.0f)));
        lightSource->setEye(rot * lightSource->getEye());
        uniformSampledLightSource->setEye(rot * static_cast<LightSource *>(uniformSampledLightSource)->getEye());
        quadTreeLightSource->setEye(rot * static_cast<LightSource *>(quadTreeLightSource)->getEye());
    }
}

void SoftShadowRenderer::displaySceneFromLightPOV(AppContext &ctx) {
    glViewport(0, 0, shadowMapWidth, shadowMapHeight);

    ShadowParams &params = ctx.shadowParams;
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

    glm::mat4 projection = ctx.geometryViewer.getProjectionMatrix();
    glm::mat4 view = ctx.geometryViewer.getViewMatrix();
    glm::mat4 model = ctx.applySceneTransform(ctx.geometryViewer.getModelMatrix());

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
    params.shadowMap = textures[SHADOW_MAP_DEPTH];
    if (params.SAVSM || params.VSSM || params.ESSM || params.MSSM) {
        params.SATShadowMap = params.SAT ? textures[SAT_SHADOW_MAP_COLOR] : textures[SHADOW_MAP_COLOR];
    } else {
        params.softShadowMap = textures[SOFT_SHADOW_MAP_COLOR];
    }
    if (params.useHierarchicalShadowMap) {
        params.hierarchicalShadowMap = textures[HIERARCHICAL_SHADOW_MAP_COLOR];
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
    if (!params.adaptiveSampling || (params.adaptiveSampling && adaptiveSamplingFinalRendering)) {
        updateLight(ctx);
        lightSource->setEye(glm::mat3(glm::rotate(180.0f, glm::vec3(0.0f, 1.0f, 0.0f))) * lightSource->getEye());
    }

    glUseProgram(shader);
    ctx.geometryViewer.setShaderProg(shader);
    ctx.textureViewer.setShaderProg(shader);

    params.shadowMap = textures[SHADOW_MAP_DEPTH];
    params.softShadowMap = textures[SOFT_SHADOW_MAP_COLOR];
    params.vertexMap = textures[VERTEX_MAP_COLOR];
    params.normalMap = textures[NORMAL_MAP_COLOR];
    params.colorMap = textures[TEXTURE_MAP_COLOR];
    params.lightMVP = lightMVP;
    if (params.useHardShadowMap) {
        params.hardShadowMap = textures[HARD_SHADOW_MAP_COLOR];
    }
    if (params.usePartialAverageBlockerDepthMap) {
        params.hardShadowMap = textures[PARTIAL_BLOCKER_SEARCH_MAP_COLOR];
    }
    if (params.useHierarchicalShadowMap) {
        params.hierarchicalShadowMap = textures[HIERARCHICAL_SHADOW_MAP_COLOR];
    }
    if (params.SAVSM || params.VSSM || params.ESSM || params.MSSM) {
        params.SATShadowMap = params.SAT ? textures[SAT_SHADOW_MAP_COLOR] : textures[SHADOW_MAP_COLOR];
    }
    if (params.SSPCSS || params.SSABSS || params.SSSM || params.SSRBSSM) {
        ctx.textureViewer.configureSeparableFilter(bilateralFilter->getOrder(), bilateralFilter->getKernel(), false,
                                                   false, bilateralFilter->getSigmaSpace(),
                                                   bilateralFilter->getSigmaColor());
    }
    if (params.monteCarlo || params.adaptiveSampling) {
        params.shadowMapArray = textureArray[0];
    }
    if (params.revectorizationBasedAdaptiveSampling) {
        params.discontinuityMapArray = textureArray[1];
        params.visibilityMap = textures[VISIBILITY_MAP_COLOR];
    }

    params.renderFromCamera = false;
    params.renderFromGBuffer = true;

    ctx.geometryViewer.setEye(ctx.cameraEye);
    ctx.geometryViewer.setLook(ctx.cameraAt);
    ctx.geometryViewer.setUp(ctx.cameraUp);
    ctx.geometryViewer.configureAmbient(ctx.windowWidth, ctx.windowHeight);
    ctx.geometryViewer.configureShadow(params);
    ctx.geometryViewer.setIsCameraViewpoint(true);

    glm::mat4 model = ctx.applySceneTransform(ctx.geometryViewer.getModelMatrix());
    ctx.geometryViewer.setModelMatrix(model);
    ctx.geometryViewer.configurePhong(lightSource->getEye(), ctx.cameraEye);
    ctx.textureViewer.drawTextureQuad();
    glUseProgram(0);
}

void SoftShadowRenderer::computeChildIndices(int level, int nodeIndex, int *childIndex) const {
    int div = static_cast<int>(std::pow(2.0f, static_cast<float>(level)));
    int x = nodeIndex % div;
    int y = nodeIndex / div;
    int baseIndex = 2 * x + static_cast<int>(std::pow(2.0f, static_cast<float>(level + 2))) * y;
    int rowStride = static_cast<int>(std::pow(2.0f, static_cast<float>(level + 1)));
    childIndex[0] = baseIndex;
    childIndex[1] = baseIndex + 1;
    childIndex[2] = baseIndex + rowStride;
    childIndex[3] = baseIndex + rowStride + 1;
}

bool SoftShadowRenderer::evaluateSubAreaLightSource(AppContext &ctx, QuadTreeLightSource *quadTree, int nodeIndex) {
    ShadowParams &params = ctx.shadowParams;
    int level = quadTree->getLevel();
    int childFactor = static_cast<int>(16.0f / std::pow(2.0f, static_cast<float>(level)));
    int parentFactor = static_cast<int>(std::pow(2.0f, static_cast<float>(level)));

    for (int index = 0; index < 4; index++) {
        int x = (index % 2) * childFactor + (nodeIndex % parentFactor) * childFactor;
        int y = (index / 2) * childFactor + (nodeIndex / parentFactor) * childFactor;

        if (quadTreeShadowMapIndices[x][y]) {
            params.localQuadTreeHash[index] = quadTreeHash[x][y];
            continue;
        }
        quadTreeShadowMapIndices[x][y] = true;

        lightSource->setEye(quadTree->getEye(index));
        lightSource->setAt(quadTree->getAt(index));

        quadTreeHash[x][y] = quadTreeShadowMapSamples;
        params.localQuadTreeHash[index] = quadTreeShadowMapSamples;

        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, textureArray[0], 0, quadTreeShadowMapSamples);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromLightPOV(ctx);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        if (params.revectorizationBasedAdaptiveSampling) {
            glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[HARD_SHADOW_MAP_DEPTH],
                                   0);
            glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, textureArray[1], 0,
                                      quadTreeShadowMapSamples);

            params.currentShadowMapSample = quadTreeShadowMapSamples;
            params.revectorizationBasedQuadTreeEvaluation = false;
            bool prevQuadTreeEvaluation = params.quadTreeEvaluation;
            params.quadTreeEvaluation = false;

            glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            displaySceneFromGBuffer(ctx, discontinuityShader);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            params.quadTreeEvaluation = prevQuadTreeEvaluation;
        }

        params.lightMVPs[quadTreeShadowMapSamples] = lightMVP;
        quadTreeShadowMapSamples++;
    }
    glFinish();

    lightSource->setEye(static_cast<LightSource *>(quadTree)->getEye());
    lightSource->setAt(static_cast<LightSource *>(quadTree)->getAt());

    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);

    if (params.revectorizationBasedAdaptiveSampling) {
        params.revectorizationBasedQuadTreeEvaluation = true;
        params.quadTreeLevel = level;
    }

    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[QUAD_TREE_REPROJECTION_FRAMEBUFFER]);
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
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[VISIBILITY_FRAMEBUFFER]);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
        ctx.textureViewer.drawTextureOnShader(textures[TEMP_VISIBILITY_MAP_COLOR], ctx.windowWidth, ctx.windowHeight);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glFinish();
        params.revectorizationBasedQuadTreeEvaluation = false;
    }

    int div = 1;
    if (params.revectorizationBasedAdaptiveSampling) {
        if (params.RPCF) {
            if (level == 0 || level == 1) {
                div = 1;
            } else if (level == 2 || level == 3) {
                div = 3;
            } else {
                div = 6;
            }
        } else {
            if (level == 0 || level == 1) {
                div = 1;
            } else if (level == 2 || level == 3) {
                div = 2;
            } else {
                div = 4;
            }
        }
    } else if (params.adaptiveSamplingLowerAccuracy) {
        div = 4;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glBeginQuery(GL_SAMPLES_PASSED, queryObject[0]);
    ctx.textureViewer.setShaderProg(quadTreeEvaluationShader);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth / div, ctx.windowHeight / div);
    ctx.textureViewer.drawTextureOnShader(textures[QUAD_TREE_REPROJECTION_COLOR], ctx.windowWidth / div,
                                          ctx.windowHeight / div);
    glEndQuery(GL_SAMPLES_PASSED);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    GLuint output = 0;
    glGetQueryObjectuiv(queryObject[0], GL_QUERY_RESULT, &output);
    glFinish();
    return output != 0;
}

void SoftShadowRenderer::evaluateAreaLightSource(AppContext &ctx, QuadTreeLightSource *quadTree, int nodeIndex) {
    if (quadTree->getLevel() == maxLevel) {
        return;
    }

    int childIndex[4] = {};
    computeChildIndices(quadTree->getLevel(), nodeIndex, childIndex);

    if (ctx.shadowParams.revectorizationBasedAdaptiveSampling && temporalCoherency) {
        if (quadTree->getLevel() == 0) {
            evaluateSubAreaLightSource(ctx, quadTree, nodeIndex);
        }

        if (quadTree->hasAnyChildren()) {
            if (!quadTree->getChildNode(0)->hasAnyChildren() && !quadTree->getChildNode(1)->hasAnyChildren() &&
                !quadTree->getChildNode(2)->hasAnyChildren() && !quadTree->getChildNode(3)->hasAnyChildren()) {
                bool isSubdivisionRequired = evaluateSubAreaLightSource(ctx, quadTree, nodeIndex);
                if (!isSubdivisionRequired) {
                    quadTree->condense();
                    return;
                }
            }

            for (int childNode = 0; childNode < 4; childNode++) {
                evaluateAreaLightSource(ctx, quadTree->getChildNode(childNode), childIndex[childNode]);
            }
            return;
        }
    }

    bool isSubdivisionRequired = evaluateSubAreaLightSource(ctx, quadTree, nodeIndex);
    if (isSubdivisionRequired) {
        quadTree->subdivide();
        for (int childNode = 0; childNode < 4; childNode++) {
            evaluateAreaLightSource(ctx, quadTree->getChildNode(childNode), childIndex[childNode]);
        }
    }
}

void SoftShadowRenderer::renderSubAreaLightSource(AppContext &ctx, QuadTreeLightSource *quadTree, int nodeIndex) {
    ShadowParams &params = ctx.shadowParams;
    int level = quadTree->getLevel();
    int childFactor = static_cast<int>(16.0f / std::pow(2.0f, static_cast<float>(level)));
    int parentFactor = static_cast<int>(std::pow(2.0f, static_cast<float>(level)));

    for (int sample = 0; sample < 4; sample++) {
        int x = (sample % 2) * childFactor + (nodeIndex % parentFactor) * childFactor;
        int y = (sample / 2) * childFactor + (nodeIndex / parentFactor) * childFactor;

        if (quadTreeShadowMapIndices[x][y]) {
            int index = quadTreeHash[x][y];
            if (index >= 0 && index < 1024) {
                params.accFactor[index] = static_cast<float>(level);
            }
            continue;
        }
        quadTreeShadowMapIndices[x][y] = true;

        lightSource->setEye(quadTree->getEye(sample));
        lightSource->setAt(quadTree->getAt(sample));

        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, textureArray[0], 0, quadTreeShadowMapSamples);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromLightPOV(ctx);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        quadTreeHash[x][y] = quadTreeShadowMapSamples;
        params.lightMVPs[quadTreeShadowMapSamples] = lightMVP;
        params.accFactor[quadTreeShadowMapSamples] = static_cast<float>(level);
        quadTreeShadowMapSamples++;
    }
}

void SoftShadowRenderer::renderAreaLightSource(AppContext &ctx, QuadTreeLightSource *quadTree, int nodeIndex) {
    if (quadTree->hasAnyChildren()) {
        int childIndex[4] = {};
        computeChildIndices(quadTree->getLevel(), nodeIndex, childIndex);
        for (int childNode = 0; childNode < 4; childNode++) {
            renderAreaLightSource(ctx, quadTree->getChildNode(childNode), childIndex[childNode]);
        }
    } else {
        renderSubAreaLightSource(ctx, quadTree, nodeIndex);
    }
}

void SoftShadowRenderer::renderHSM(AppContext &ctx) {
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HIERARCHICAL_SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[HIERARCHICAL_SHADOW_MAP_DEPTH],
                           0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[HIERARCHICAL_SHADOW_MAP_COLOR],
                           0);
    ctx.textureViewer.setShaderProg(prepareMinMaxShader);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, shadowMapWidth, shadowMapHeight);
    glUseProgram(prepareMinMaxShader);
    glUniform1f(glGetUniformLocation(prepareMinMaxShader, "HSMAlpha"), ctx.shadowParams.HSMAlpha);
    glUniform1f(glGetUniformLocation(prepareMinMaxShader, "HSMBeta"), ctx.shadowParams.HSMBeta);
    ctx.textureViewer.drawTextureOnShader(textures[SHADOW_MAP_DEPTH], shadowMapWidth, shadowMapHeight);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    int m = static_cast<int>(std::log(static_cast<float>(shadowMapWidth)) / std::log(2.0f));
    for (int iteration = 1; iteration < m; iteration++) {
        int factor = static_cast<int>(std::pow(2.0f, static_cast<float>(iteration)));

        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_DEPTH], 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR],
                               iteration);
        ctx.textureViewer.setShaderProg(minMaxShader);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, shadowMapWidth / factor, shadowMapHeight / factor);
        glUseProgram(minMaxShader);
        glUniform1i(glGetUniformLocation(minMaxShader, "iteration"), iteration);
        ctx.textureViewer.drawTextureOnShader(textures[HIERARCHICAL_SHADOW_MAP_COLOR], shadowMapWidth / factor,
                                              shadowMapHeight / factor);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HIERARCHICAL_SHADOW_FRAMEBUFFER]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                               textures[HIERARCHICAL_SHADOW_MAP_DEPTH], 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                               textures[HIERARCHICAL_SHADOW_MAP_COLOR], iteration);
        ctx.textureViewer.setShaderProg(copyImageShader);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, shadowMapWidth / factor, shadowMapHeight / factor);
        ctx.textureViewer.drawTextureOnShader(textures[TEMP_SHADOW_MAP_COLOR], shadowMapWidth / factor,
                                              shadowMapHeight / factor);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void SoftShadowRenderer::renderMonteCarlo(AppContext &ctx) {
    ensureAccurateSoftShadowResources(ctx, false);

    ctx.textureViewer.setShaderProg(clearImageShader);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.drawTextureOnShader(textures[SHADOW_MAP_COLOR], ctx.windowWidth, ctx.windowHeight);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    updateLight(ctx);
    lightSource->setEye(static_cast<LightSource *>(uniformSampledLightSource)->getEye());
    lightSource->setAt(static_cast<LightSource *>(uniformSampledLightSource)->getAt());

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromCameraPOV(ctx, ctx.commonGBufferShader);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    int pointLightSample = 0;
    while (pointLightSample < uniformSampledLightSource->getNumberOfPointLights()) {
        lightSource->setEye(uniformSampledLightSource->getEye(pointLightSample));
        lightSource->setAt(uniformSampledLightSource->getAt(pointLightSample));

        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, textureArray[0], 0, pointLightSample);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        displaySceneFromLightPOV(ctx);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        ctx.shadowParams.lightMVPs[pointLightSample] = lightMVP;
        pointLightSample++;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    lightSource->setEye(static_cast<LightSource *>(uniformSampledLightSource)->getEye());
    lightSource->setAt(static_cast<LightSource *>(uniformSampledLightSource)->getAt());

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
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
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.drawTextureOnShader(textures[SHADOW_MAP_COLOR], ctx.windowWidth, ctx.windowHeight);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    updateLight(ctx);
    if (!(params.revectorizationBasedAdaptiveSampling && temporalCoherency && !firstFrame)) {
        quadTreeLightSource->buildFirstLevel();
        firstFrame = false;
    } else {
        quadTreeLightSource->updateReferenceSamples(static_cast<LightSource *>(quadTreeLightSource)->getEye(),
                                                    static_cast<LightSource *>(quadTreeLightSource)->getAt());
    }

    lightSource->setEye(static_cast<LightSource *>(quadTreeLightSource)->getEye());
    lightSource->setAt(static_cast<LightSource *>(quadTreeLightSource)->getAt());

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromCameraPOV(ctx, ctx.commonGBufferShader);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    for (int x = 0; x < 17; x++) {
        for (int y = 0; y < 17; y++) {
            quadTreeShadowMapIndices[x][y] = false;
            quadTreeHash[x][y] = -1;
        }
    }

    quadTreeShadowMapSamples = 0;
    params.quadTreeEvaluation = true;
    evaluateAreaLightSource(ctx, quadTreeLightSource, quadTreeLightSource->getLevel());
    params.quadTreeEvaluation = false;

    renderAreaLightSource(ctx, quadTreeLightSource, quadTreeLightSource->getLevel());

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[HARD_SHADOW_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[HARD_SHADOW_MAP_COLOR], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    lightSource->setEye(static_cast<LightSource *>(quadTreeLightSource)->getEye());
    lightSource->setAt(static_cast<LightSource *>(quadTreeLightSource)->getAt());

    params.numberOfSamples = quadTreeShadowMapSamples;
    adaptiveSamplingFinalRendering = true;
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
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
        delete quadTreeLightSource;
        quadTreeLightSource = new QuadTreeLightSource(lightSource);
    }
}

#ifdef RTS_HAS_CUDA
void SoftShadowRenderer::computeEDT(AppContext &ctx) {
    ensureCudaInitialized(ctx);

    ShadowParams &params = ctx.shadowParams;
    pbaCudaBindTexture(cudaResources);
    pba2DSoftShadowVoronoiDiagram(16, 16, 16, params.shadowIntensity);
    pbaCudaUnbindTexture(cudaResources);

    ctx.textureViewer.setShaderProg(meanFilterShader);
    ctx.geometryViewer.setShaderProg(meanFilterShader);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.configureSeparableFilter(params.kernelSize, true, false, params.shadowIntensity);
    ctx.geometryViewer.configurePhong(lightSource->getEye(), ctx.cameraEye);
    ctx.geometryViewer.configureGBuffer(params);
    ctx.geometryViewer.configureLinearization();
    ctx.textureViewer.drawTextureOnShader(textures[CUDA_MAP_COLOR], ctx.windowWidth, ctx.windowHeight);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.configureSeparableFilter(params.kernelSize, false, true, params.shadowIntensity);
    ctx.geometryViewer.configurePhong(lightSource->getEye(), ctx.cameraEye);
    ctx.geometryViewer.configureGBuffer(params);
    ctx.geometryViewer.configureLinearization();
    ctx.textureViewer.drawTextureOnShader(textures[HARD_SHADOW_MAP_COLOR], ctx.windowWidth, ctx.windowHeight);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}
#endif

void SoftShadowRenderer::renderSoftShadows(AppContext &ctx) {
    ShadowParams &params = ctx.shadowParams;

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromCameraPOV(ctx, ctx.commonGBufferShader);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SHADOW_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromLightPOV(ctx);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindTexture(GL_TEXTURE_2D, textures[SHADOW_MAP_COLOR]);
    glGenerateMipmap(GL_TEXTURE_2D);

    if (params.SAT) {
        int m = static_cast<int>(std::log(static_cast<float>(shadowMapWidth)) / std::log(2.0f));
        for (int iteration = 0; iteration < m; iteration++) {
            glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            glViewport(0, 0, shadowMapWidth, shadowMapHeight);
            ctx.textureViewer.setShaderProg(satHorizontalPassShader);
            glUseProgram(satHorizontalPassShader);
            glUniform1i(glGetUniformLocation(satHorizontalPassShader, "iteration"), iteration);
            if (iteration == 0) {
                ctx.textureViewer.drawTextureOnShader(textures[SHADOW_MAP_COLOR], shadowMapWidth, shadowMapHeight);
            } else {
                ctx.textureViewer.drawTextureOnShader(textures[SAT_SHADOW_MAP_COLOR], shadowMapWidth, shadowMapHeight);
            }
            glBindFramebuffer(GL_FRAMEBUFFER, 0);

            glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SAT_SHADOW_FRAMEBUFFER]);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            glViewport(0, 0, shadowMapWidth, shadowMapHeight);
            ctx.textureViewer.setShaderProg(satVerticalPassShader);
            glUseProgram(satVerticalPassShader);
            glUniform1i(glGetUniformLocation(satVerticalPassShader, "iteration"), iteration);
            ctx.textureViewer.drawTextureOnShader(textures[TEMP_SHADOW_MAP_COLOR], shadowMapWidth, shadowMapHeight);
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
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
        displaySceneFromGBuffer(ctx, smsrShader);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        ctx.textureViewer.setShaderProg(edgeFilterShader);
        ctx.geometryViewer.setShaderProg(edgeFilterShader);
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[CUDA_FRAMEBUFFER]);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
        ctx.textureViewer.configureSeparableFilter(1, false, false, params.shadowIntensity);
        ctx.geometryViewer.configurePhong(lightSource->getEye(), ctx.cameraEye);
        ctx.geometryViewer.configureGBuffer(params);
        ctx.geometryViewer.configureShadow(params);
        ctx.geometryViewer.configureLinearization();
        ctx.textureViewer.drawTextureOnShader(textures[SOFT_SHADOW_MAP_COLOR], ctx.windowWidth, ctx.windowHeight);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        computeEDT(ctx);
#endif
    } else {
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
        glBeginQuery(GL_SAMPLES_PASSED, queryObject[0]);
        if (params.RBSSM) {
            displaySceneFromGBuffer(ctx, rbssmShader);
        } else {
            displaySceneFromGBuffer(ctx, plausibleSoftShadowShader);
        }
        glEndQuery(GL_SAMPLES_PASSED);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        GLuint output = 0;
        glGetQueryObjectuiv(queryObject[0], GL_QUERY_RESULT, &output);
    }
}

void SoftShadowRenderer::renderScreenSpaceSoftShadows(AppContext &ctx) {
    ShadowParams &params = ctx.shadowParams;

    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    ctx.textureViewer.setShaderProg(clearImageShader);
    ctx.textureViewer.drawTextureOnShader(textures[SHADOW_MAP_COLOR], shadowMapWidth, shadowMapHeight);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromCameraPOV(ctx, ctx.commonGBufferShader);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SHADOW_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromLightPOV(ctx);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    if (params.useHierarchicalShadowMap) {
        renderHSM(ctx);
    }

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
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
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[CUDA_FRAMEBUFFER]);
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
            glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[PARTIAL_BLOCKER_SEARCH_MAP_FRAMEBUFFER]);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            displaySceneFromGBuffer(ctx, partialBlockerSearchShader);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            params.useHardShadowMap = false;
        }

        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        if (params.SSPCSS || params.SSSM) {
            params.usePartialAverageBlockerDepthMap = true;
            glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
        } else {
            params.useHardShadowMap = true;
            glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[PARTIAL_BLOCKER_SEARCH_MAP_FRAMEBUFFER]);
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
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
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
    int nextSize = ctx.shadowParams.kernelSize + delta;
    if (nextSize >= 1) {
        ctx.shadowParams.kernelSize = nextSize;
    }
}

glm::vec3 SoftShadowRenderer::getLightEye(const AppContext &ctx) const {
    return (lightSource != nullptr) ? lightSource->getEye() : ctx.computeLightPosition();
}

glm::vec3 SoftShadowRenderer::getLightAt(const AppContext &ctx) const {
    return (lightSource != nullptr) ? lightSource->getAt() : ctx.lightAt;
}

void SoftShadowRenderer::cleanup() {
#ifdef RTS_HAS_CUDA
    if (cudaInitialized) {
        if (cudaResources[0] != nullptr) {
            cudaGraphicsUnregisterResource(cudaResources[0]);
            cudaResources[0] = nullptr;
        }
        if (cudaResources[1] != nullptr) {
            cudaGraphicsUnregisterResource(cudaResources[1]);
            cudaResources[1] = nullptr;
        }
        cudaInitialized = false;
    }
#endif

    if (initialized) {
        GLuint *shaders[] = {&clearImageShader,
                             &copyImageShader,
                             &hardShadowShader,
                             &rsmssShader,
                             &smsrShader,
                             &discontinuityShader,
                             &momentShader,
                             &exponentialShader,
                             &satHorizontalPassShader,
                             &satVerticalPassShader,
                             &prepareMinMaxShader,
                             &minMaxShader,
                             &partialBlockerSearchShader,
                             &partialShadowFilteringShader,
                             &screenSpacePenumbraSizeEstimationShader,
                             &screenSpaceSoftShadowShader,
                             &meanFilterShader,
                             &edgeFilterShader,
                             &quadTreeReprojectionShader,
                             &quadTreeEvaluationShader,
                             &revectorizationBasedQuadTreeReprojectionShader,
                             &plausibleSoftShadowShader,
                             &rbssmShader,
                             &accurateSoftShadowShader,
                             &revectorizationBasedAccurateSoftShadowShader};
        for (GLuint *shader : shaders) {
            if (*shader != 0) {
                glDeleteProgram(*shader);
                *shader = 0;
            }
        }
        if (textureArray[0] != 0) {
            glDeleteTextures(2, textureArray);
            for (GLuint &tex : textureArray) {
                tex = 0;
            }
        }
        if (textures[0] != 0) {
            glDeleteTextures(30, textures);
            for (GLuint &tex : textures) {
                tex = 0;
            }
        }
        if (frameBuffer[0] != 0) {
            glDeleteFramebuffers(20, frameBuffer);
            for (GLuint &fbo : frameBuffer) {
                fbo = 0;
            }
        }
        if (queryObject[0] != 0) {
            glDeleteQueries(1, queryObject);
            queryObject[0] = 0;
        }
        delete bilateralFilter;
        bilateralFilter = nullptr;
        initialized = false;
    }

    delete quadTreeLightSource;
    quadTreeLightSource = nullptr;
    delete uniformSampledLightSource;
    uniformSampledLightSource = nullptr;
    delete lightSource;
    lightSource = nullptr;
    depthShadowMapArrayAllocated = false;
    discontinuityMapArrayAllocated = false;
}
