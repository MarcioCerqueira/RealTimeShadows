#include "Apps/HardShadowRenderer.h"

#include <iostream>
#include "Viewers/shader.h"
#ifdef RTS_HAS_CUDA
#include "EDT/pba2D.h"
#endif

namespace {

enum HardTextureSlot : std::uint8_t {
    SHADOW_MAP_DEPTH = 0,
    SHADOW_MAP_COLOR = 1,
    FILTER_X_MAP_DEPTH = 2,
    FILTER_X_MAP_COLOR = 3,
    FILTER_Y_MAP_DEPTH = 4,
    FILTER_Y_MAP_COLOR = 5,
    GBUFFER_MAP_DEPTH = 6,
    VERTEX_MAP_COLOR = 7,
    NORMAL_MAP_COLOR = 8,
    TEXTURE_MAP_COLOR = 9,
    HARD_SHADOW_DEPTH = 10,
    HARD_SHADOW_COLOR = 11,
    POSITION_MAP_COLOR = 12
};

enum HardFramebufferSlot : std::uint8_t {
    SHADOW_FRAMEBUFFER = 0,
    FILTER_X_FRAMEBUFFER = 1,
    FILTER_Y_FRAMEBUFFER = 2,
    GBUFFER_FRAMEBUFFER = 3,
    HARD_SHADOW_FRAMEBUFFER = 4
};

} // namespace

void HardShadowRenderer::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    glGenTextures(static_cast<GLsizei>(textures.size()), textures.data());
    glGenFramebuffers(static_cast<GLsizei>(frameBuffer.size()), frameBuffer.data());

    gaussianFilter.reset(new Filter());
    gaussianFilter->buildGaussianKernel(7);

    const float *nullFloat = nullptr;
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[SHADOW_MAP_COLOR], shadowMapWidth, shadowMapHeight);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[FILTER_X_MAP_COLOR], ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[FILTER_Y_MAP_COLOR], ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[VERTEX_MAP_COLOR], ctx.windowWidth, ctx.windowHeight,
                                      GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[NORMAL_MAP_COLOR], ctx.windowWidth, ctx.windowHeight,
                                      GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[TEXTURE_MAP_COLOR], ctx.windowWidth, ctx.windowHeight,
                                      GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[HARD_SHADOW_COLOR], ctx.windowWidth, ctx.windowHeight,
                                      GL_NEAREST);
    ctx.textureViewer.loadRGBATexture(nullFloat, textures[POSITION_MAP_COLOR], ctx.windowWidth, ctx.windowHeight,
                                      GL_NEAREST);

    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[SHADOW_MAP_DEPTH], shadowMapWidth, shadowMapHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[FILTER_X_MAP_DEPTH], ctx.windowWidth,
                                                ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[FILTER_Y_MAP_DEPTH], ctx.windowWidth,
                                                ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[GBUFFER_MAP_DEPTH], ctx.windowWidth,
                                                ctx.windowHeight);
    ctx.textureViewer.loadDepthComponentTexture(nullFloat, textures[HARD_SHADOW_DEPTH], ctx.windowWidth,
                                                ctx.windowHeight);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[SHADOW_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[SHADOW_MAP_COLOR], 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
        std::cout << "FBO OK\n";
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[FILTER_X_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[FILTER_X_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[FILTER_X_MAP_COLOR], 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
        std::cout << "FBO OK\n";
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[FILTER_Y_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[FILTER_Y_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[FILTER_Y_MAP_COLOR], 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
        std::cout << "FBO OK\n";
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[GBUFFER_MAP_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[VERTEX_MAP_COLOR], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[NORMAL_MAP_COLOR], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, textures[TEXTURE_MAP_COLOR], 0);
    const std::array<GLenum, 3> gBufferAttachments = {
        {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2}};
    glDrawBuffers(static_cast<GLsizei>(gBufferAttachments.size()), gBufferAttachments.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[HARD_SHADOW_DEPTH], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[HARD_SHADOW_COLOR], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[POSITION_MAP_COLOR], 0);
    const std::array<GLenum, 2> shadowBufferAttachments = {{GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1}};
    glDrawBuffers(static_cast<GLsizei>(shadowBufferAttachments.size()), shadowBufferAttachments.data());
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
        std::cout << "FBO OK\n";
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    shadowMappingShader = loadShaderProgram("Shaders/HardShadow/Shadow");
    momentsShader = loadShaderProgram("Shaders/HardShadow/ShadowMap/Moments");
    exponentialShader = loadShaderProgram("Shaders/HardShadow/ShadowMap/Exponential");
    exponentialMomentShader = loadShaderProgram("Shaders/HardShadow/ShadowMap/ExponentialMoments");
    gaussianFilterShader = loadShaderProgram("Shaders/HardShadow/Filter/GaussianFilter");
    logGaussianFilterShader = loadShaderProgram("Shaders/HardShadow/Filter/LogGaussianFilter");
    meanFilterShader = loadShaderProgram("Shaders/HardShadow/Filter/MeanFilter");
    morphologyFilterShader = loadShaderProgram("Shaders/HardShadow/Filter/MorphologyFilter");
    conservativeRbsmShader = loadShaderProgram("Shaders/HardShadow/RBSM/ConservativeSMSR");
    nonConservativeRbsmShader = loadShaderProgram("Shaders/HardShadow/RBSM/NonConservativeSMSR");
    filteredRbsmShader = loadShaderProgram("Shaders/HardShadow/RBSM/FilteredRBSM");

    initialized = true;
}

#ifdef RTS_HAS_CUDA
void HardShadowRenderer::ensureCudaInitialized(AppContext &ctx) {
    if (cudaInitialized) {
        return;
    }

    ctx.ensureCudaPbaInitialized();
    cudaGraphicsGLRegisterImage(&cudaResources[0], textures[HARD_SHADOW_COLOR], GL_TEXTURE_2D, 0);
    cudaGraphicsGLRegisterImage(&cudaResources[1], textures[POSITION_MAP_COLOR], GL_TEXTURE_2D, 0);
    cudaMalloc(reinterpret_cast<void **>(&gpuNormalizedEDTImage),
               static_cast<size_t>(ctx.windowWidth) * static_cast<size_t>(ctx.windowHeight) * 4 * sizeof(float));
    cudaInitialized = true;
}
#endif

void HardShadowRenderer::selectTechnique(AppContext &ctx, HardShadowTechnique technique) {
    ctx.resetAllShadowParams();

    ShadowParams &params = ctx.shadowParams;
    params.shadowMapWidth = shadowMapWidth;
    params.shadowMapHeight = shadowMapHeight;
    params.penumbraSize = ctx.penumbraSize;
    params.maxSearch = 16;
    params.depthThreshold = ctx.sceneLoader->getDepthThreshold();
    params.shadowIntensity = ctx.shadowIntensity;
    params.conservative = false;

    switch (technique) {
    case HardShadowTechnique::TraditionalSM:
        params.naive = true;
        break;
    case HardShadowTechnique::BilinearPCF:
        params.bilinearPCF = true;
        break;
    case HardShadowTechnique::TricubicPCF:
        params.tricubicPCF = true;
        break;
    case HardShadowTechnique::VSM:
        params.VSM = true;
        break;
    case HardShadowTechnique::ESM:
        params.ESM = true;
        break;
    case HardShadowTechnique::EVSM:
        params.EVSM = true;
        break;
    case HardShadowTechnique::MSM:
        params.MSM = true;
        break;
    case HardShadowTechnique::ConservativeSMSR:
        params.SMSR = true;
        params.conservative = true;
        break;
    case HardShadowTechnique::NonConservativeSMSR:
        params.SMSR = true;
        params.conservative = false;
        break;
    case HardShadowTechnique::RSMSS:
        params.RSMSS = true;
        break;
    case HardShadowTechnique::RPCFPlusSMSR:
        params.RPCFPlusSMSR = true;
        break;
    case HardShadowTechnique::RPCFPlusRSMSS:
        params.RPCFPlusRSMSS = true;
        break;
    case HardShadowTechnique::EDTSM:
        params.EDTSM = true;
        break;
    }
}

void HardShadowRenderer::displaySceneFromLightPOV(AppContext &ctx) {
    glViewport(0, 0, shadowMapWidth, shadowMapHeight);

    const glm::vec3 lightEye = ctx.computeLightPosition();
    const ShadowParams &params = ctx.shadowParams;

    if (params.VSM || params.MSM) {
        glUseProgram(momentsShader);
        ctx.geometryViewer.setShaderProg(momentsShader);
        ctx.geometryViewer.configureMoments(params);
        ctx.geometryViewer.configureLinearization();
    } else if (params.ESM) {
        glUseProgram(exponentialShader);
        ctx.geometryViewer.setShaderProg(exponentialShader);
        ctx.geometryViewer.configureLinearization();
    } else if (params.EVSM) {
        glUseProgram(exponentialMomentShader);
        ctx.geometryViewer.setShaderProg(exponentialMomentShader);
        ctx.geometryViewer.configureLinearization();
    } else {
        glUseProgram(ctx.commonSceneShader);
        ctx.geometryViewer.setShaderProg(ctx.commonSceneShader);
    }

    glPolygonOffset(4.0f, 20.0f);
    glEnable(GL_POLYGON_OFFSET_FILL);

    ctx.geometryViewer.setEye(lightEye);
    ctx.geometryViewer.setLook(ctx.lightAt);
    ctx.geometryViewer.setUp(ctx.lightUp);
    ctx.geometryViewer.configureAmbient(shadowMapWidth, shadowMapHeight);
    ctx.geometryViewer.setIsCameraViewpoint(false);

    const glm::mat4 projection = ctx.geometryViewer.getProjectionMatrix();
    const glm::mat4 view = ctx.geometryViewer.getViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(ctx.geometryViewer.getModelMatrix());

    lightMVP = projection * view * model;
    lightMV = view * model;
    lightP = projection;

    ctx.drawSceneMesh(lightEye);
    glUseProgram(0);

    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);
}

void HardShadowRenderer::displaySceneFromCameraPOV(AppContext &ctx, GLuint shader) {
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glm::vec3 lightEye = ctx.computeLightPosition();
    lightEye = glm::mat3(glm::rotate(180.0f, glm::vec3(0.0f, 1.0f, 0.0f))) * lightEye;

    glUseProgram(shader);
    ctx.geometryViewer.setShaderProg(shader);
    ctx.shadowParams.lightMVP = lightMVP;
    ctx.shadowParams.lightMV = lightMV;
    ctx.shadowParams.lightP = lightP;
    ctx.geometryViewer.setEye(ctx.cameraEye);
    ctx.geometryViewer.setLook(ctx.cameraAt);
    ctx.geometryViewer.setUp(ctx.cameraUp);
    ctx.geometryViewer.configureAmbient(ctx.windowWidth, ctx.windowHeight);
    ctx.geometryViewer.configureShadow(ctx.shadowParams);
    ctx.geometryViewer.setIsCameraViewpoint(true);

    ctx.drawSceneMesh(lightEye);
    glUseProgram(0);
}

void HardShadowRenderer::displaySceneFromGBuffer(AppContext &ctx, GLuint shader) {
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glm::vec3 lightEye = ctx.computeLightPosition();
    lightEye = glm::mat3(glm::rotate(180.0f, glm::vec3(0.0f, 1.0f, 0.0f))) * lightEye;

    glUseProgram(shader);
    ctx.geometryViewer.setShaderProg(shader);
    ctx.textureViewer.setShaderProg(shader);

    ShadowParams &params = ctx.shadowParams;
    if (params.useHardShadowMap) {
        params.hardShadowMap = textures[HARD_SHADOW_COLOR];
    }
    if (params.VSM || params.ESM || params.EVSM || params.MSM) {
        params.shadowMap = textures[FILTER_Y_MAP_COLOR];
    } else {
        params.shadowMap = textures[SHADOW_MAP_DEPTH];
    }
    params.vertexMap = textures[VERTEX_MAP_COLOR];
    params.normalMap = textures[NORMAL_MAP_COLOR];
    params.colorMap = textures[TEXTURE_MAP_COLOR];
    params.kernelOrder = gaussianFilter->getOrder();
    params.lightMVP = lightMVP;
    params.lightMV = lightMV;
    params.lightP = lightP;

    ctx.geometryViewer.setEye(ctx.cameraEye);
    ctx.geometryViewer.setLook(ctx.cameraAt);
    ctx.geometryViewer.setUp(ctx.cameraUp);
    ctx.geometryViewer.configureAmbient(ctx.windowWidth, ctx.windowHeight);
    ctx.geometryViewer.configureGBuffer(params);
    if (params.SMSR || params.RSMSS || params.RPCFPlusSMSR || params.RPCFPlusRSMSS || params.EDTSM) {
        ctx.geometryViewer.configureRevectorization(params, ctx.windowWidth, ctx.windowHeight);
    } else {
        ctx.geometryViewer.configureShadow(params);
    }
    ctx.geometryViewer.setIsCameraViewpoint(true);

    const glm::mat4 model = ctx.applySceneTransform(ctx.geometryViewer.getModelMatrix());
    ctx.geometryViewer.setModelMatrix(model);
    ctx.geometryViewer.configurePhong(lightEye, ctx.cameraEye);
    ctx.textureViewer.drawTextureQuad();
    glUseProgram(0);
}

void HardShadowRenderer::renderShadowMap(AppContext &ctx) {
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SHADOW_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromLightPOV(ctx);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void HardShadowRenderer::renderGBuffer(AppContext &ctx) {
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromCameraPOV(ctx, ctx.commonGBufferShader);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void HardShadowRenderer::filterShadowMap(AppContext &ctx) {
    const ShadowParams &params = ctx.shadowParams;
    if (params.VSM || params.MSM || params.EVSM) {
        ctx.textureViewer.setShaderProg(gaussianFilterShader);
    } else {
        ctx.textureViewer.setShaderProg(logGaussianFilterShader);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[FILTER_X_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.configureSeparableFilter(gaussianFilter->getKernel(), true, false);
    ctx.textureViewer.drawTextureOnShader(textures[SHADOW_MAP_COLOR], ctx.windowWidth, ctx.windowHeight, true);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[FILTER_Y_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.configureSeparableFilter(gaussianFilter->getKernel(), false, true);
    ctx.textureViewer.drawTextureOnShader(textures[FILTER_X_MAP_COLOR], ctx.windowWidth, ctx.windowHeight, true);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindTexture(GL_TEXTURE_2D, textures[FILTER_Y_MAP_COLOR]);
    glGenerateMipmap(GL_TEXTURE_2D);
}

void HardShadowRenderer::computeHardShadows(AppContext &ctx) {
    const ShadowParams &params = ctx.shadowParams;
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (params.SMSR || params.RPCFPlusSMSR || params.EDTSM) {
        if (params.conservative) {
            displaySceneFromGBuffer(ctx, conservativeRbsmShader);
        } else {
            displaySceneFromGBuffer(ctx, nonConservativeRbsmShader);
        }
    } else if (params.RSMSS || params.RPCFPlusRSMSS) {
        displaySceneFromGBuffer(ctx, filteredRbsmShader);
    } else {
        displaySceneFromGBuffer(ctx, shadowMappingShader);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

#ifdef RTS_HAS_CUDA
void HardShadowRenderer::filterHardShadowsUsingEDT(AppContext &ctx) {
    ensureCudaInitialized(ctx);

    const ShadowParams &params = ctx.shadowParams;
    pbaCudaBindTexture(cudaResources.data());
    pba2DVoronoiDiagram(16, 16, 16);
    pbaNormalizeEDT(gpuNormalizedEDTImage, static_cast<float>(params.penumbraSize) / 5.0f, params.shadowIntensity);
    pbaCudaUnbindTexture(cudaResources.data());

    glm::vec3 lightEye = ctx.computeLightPosition();
    lightEye = glm::mat3(glm::rotate(180.0f, glm::vec3(0.0f, 1.0f, 0.0f))) * lightEye;

    // Remove skeleton artifacts using screen-space Gaussian blur
    ctx.textureViewer.setShaderProg(meanFilterShader);
    ctx.geometryViewer.setShaderProg(meanFilterShader);
    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[FILTER_X_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.configureSeparableFilter(gaussianFilter->getOrder(), true, false, params.shadowIntensity);
    ctx.geometryViewer.configurePhong(lightEye, ctx.cameraEye);
    ctx.geometryViewer.configureGBuffer(params);
    ctx.geometryViewer.configureLinearization();
    ctx.textureViewer.drawTextureOnShader(textures[HARD_SHADOW_COLOR], ctx.windowWidth, ctx.windowHeight, true);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.textureViewer.configureSeparableFilter(gaussianFilter->getOrder(), false, true, params.shadowIntensity);
    ctx.geometryViewer.configurePhong(lightEye, ctx.cameraEye);
    ctx.geometryViewer.configureGBuffer(params);
    ctx.geometryViewer.configureLinearization();
    ctx.textureViewer.drawTextureOnShader(textures[FILTER_X_MAP_COLOR], ctx.windowWidth, ctx.windowHeight, true);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}
#endif

void HardShadowRenderer::shadeScene(AppContext &ctx) {
    ctx.shadowParams.useHardShadowMap = true;
    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    displaySceneFromGBuffer(ctx, ctx.commonPhongShadingShader);
    ctx.shadowParams.useHardShadowMap = false;
}

void HardShadowRenderer::render(AppContext &ctx) {
    ensureInitialized(ctx);

    ShadowParams &params = ctx.shadowParams;
    params.shadowIntensity = ctx.shadowIntensity;
    params.penumbraSize = ctx.penumbraSize;

    renderShadowMap(ctx);
    if (params.VSM || params.ESM || params.EVSM || params.MSM) {
        filterShadowMap(ctx);
    }
    renderGBuffer(ctx);
    computeHardShadows(ctx);
#ifdef RTS_HAS_CUDA
    if (params.EDTSM) {
        filterHardShadowsUsingEDT(ctx);
    }
#endif
    shadeScene(ctx);
}

void HardShadowRenderer::adjustGaussianKernelOrder(int delta) {
    if (!gaussianFilter) {
        return;
    }
    const int nextOrder = gaussianFilter->getOrder() + delta;
    if (nextOrder >= 3) {
        gaussianFilter->buildGaussianKernel(nextOrder);
    }
}

int HardShadowRenderer::getGaussianKernelOrder() const {
    return gaussianFilter ? gaussianFilter->getOrder() : 0;
}

void HardShadowRenderer::cleanup() {
#ifdef RTS_HAS_CUDA
    if (cudaInitialized) {
        for (cudaGraphicsResource_t &res : cudaResources) {
            if (res != nullptr) {
                cudaGraphicsUnregisterResource(res);
                res = nullptr;
            }
        }
        if (gpuNormalizedEDTImage != nullptr) {
            cudaFree(gpuNormalizedEDTImage);
            gpuNormalizedEDTImage = nullptr;
        }
        cudaInitialized = false;
    }
#endif

    if (initialized) {
        const std::array<GLuint *, 11> shaders = {
            {&shadowMappingShader, &momentsShader, &exponentialShader, &exponentialMomentShader, &gaussianFilterShader,
             &logGaussianFilterShader, &meanFilterShader, &morphologyFilterShader, &conservativeRbsmShader,
             &nonConservativeRbsmShader, &filteredRbsmShader}};
        for (GLuint *shader : shaders) {
            if (*shader != 0) {
                glDeleteProgram(*shader);
                *shader = 0;
            }
        }
        if (textures[0] != 0) {
            glDeleteTextures(static_cast<GLsizei>(textures.size()), textures.data());
            textures.fill(0);
        }
        if (frameBuffer[0] != 0) {
            glDeleteFramebuffers(static_cast<GLsizei>(frameBuffer.size()), frameBuffer.data());
            frameBuffer.fill(0);
        }
        gaussianFilter.reset();
        initialized = false;
    }
}
