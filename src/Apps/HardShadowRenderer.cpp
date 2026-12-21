#include "Apps/HardShadowRenderer.h"

#include <cmath>
#include <ranges>
#include <utility>
#ifdef RTS_HAS_CUDA
#include "EDT/pba2D.h"
#endif

namespace {

std::vector<float> buildGaussianKernel(int order) {
    if (order <= 0) {
        return {};
    }

    std::vector<float> kernel(static_cast<size_t>(order));
    const float norm = std::pow(2.0f, static_cast<float>(order - 1));
    int coef = 1;
    for (auto [j, weight] : std::views::enumerate(kernel)) {
        if (j == 0) {
            coef = 1;
        } else {
            coef = coef * (order - static_cast<int>(j)) / static_cast<int>(j);
        }
        weight = static_cast<float>(coef) / norm;
    }
    return kernel;
}

} // namespace

void HardShadowRenderer::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    gaussianKernelOrder = 7;
    gaussianKernel = buildGaussianKernel(gaussianKernelOrder);

    shadowMapColor.createRGBA32F(shadowMapWidth, shadowMapHeight);
    filterXColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight);
    filterYColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight);
    hardShadowColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    positionMapColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);

    shadowMapDepth.createDepth32F(shadowMapWidth, shadowMapHeight);
    filterXDepth.createDepth32F(ctx.windowWidth, ctx.windowHeight);
    filterYDepth.createDepth32F(ctx.windowWidth, ctx.windowHeight);
    hardShadowDepth.createDepth32F(ctx.windowWidth, ctx.windowHeight);

    shadowFBO.create(shadowMapDepth.id(), {shadowMapColor.id()}, true);
    filterXFBO.create(filterXDepth.id(), {filterXColor.id()}, true);
    filterYFBO.create(filterYDepth.id(), {filterYColor.id()}, true);
    hardShadowFBO.create(hardShadowDepth.id(), {hardShadowColor.id(), positionMapColor.id()}, true);

    shadowMappingShader = ShaderProgram::loadFullscreen("Shaders/HardShadow/Shadow.frag");
    momentsShader = ShaderProgram::loadShadowMap("Shaders/HardShadow/ShadowMap/Moments.frag");
    exponentialShader = ShaderProgram::loadShadowMap("Shaders/HardShadow/ShadowMap/Exponential.frag");
    exponentialMomentShader = ShaderProgram::loadShadowMap("Shaders/HardShadow/ShadowMap/ExponentialMoments.frag");
    gaussianFilterShader = ShaderProgram::loadFullscreen("Shaders/HardShadow/Filter/GaussianFilter.frag");
    logGaussianFilterShader = ShaderProgram::loadFullscreen("Shaders/HardShadow/Filter/LogGaussianFilter.frag");
    meanFilterShader = ShaderProgram::loadFullscreen("Shaders/HardShadow/Filter/MeanFilter.frag");
    conservativeRbsmShader = ShaderProgram::loadFullscreen("Shaders/HardShadow/RBSM/ConservativeSMSR.frag");
    nonConservativeRbsmShader = ShaderProgram::loadFullscreen("Shaders/HardShadow/RBSM/NonConservativeSMSR.frag");
    filteredRbsmShader = ShaderProgram::loadFullscreen("Shaders/HardShadow/RBSM/FilteredRBSM.frag");

    initialized = true;
}

#ifdef RTS_HAS_CUDA
void HardShadowRenderer::ensureCudaInitialized(AppContext &ctx) {
    if (cudaInitialized) {
        return;
    }

    ctx.ensureCudaPbaInitialized();
    cudaGraphicsGLRegisterImage(&cudaResources[0], hardShadowColor.id(), GL_TEXTURE_2D, 0);
    cudaGraphicsGLRegisterImage(&cudaResources[1], positionMapColor.id(), GL_TEXTURE_2D, 0);
    cudaMalloc(reinterpret_cast<void **>(&gpuNormalizedEDTImage),
               static_cast<size_t>(ctx.windowWidth) * static_cast<size_t>(ctx.windowHeight) * 4 * sizeof(float));
    cudaInitialized = true;
}
#endif

void HardShadowRenderer::selectTechnique(AppContext &ctx, TechniqueId technique) {
    ctx.resetAllShadowParams(technique);

    ShadowParams &params = ctx.shadowParams;
    params.shadowMapWidth = shadowMapWidth;
    params.shadowMapHeight = shadowMapHeight;
    params.penumbraSize = ctx.penumbraSize;
    params.maxSearch = 16;
    params.depthThreshold = ctx.sceneLoader->getDepthThreshold();
    params.shadowIntensity = ctx.shadowIntensity;
}

void HardShadowRenderer::displaySceneFromLightPOV(AppContext &ctx) {
    const glm::vec3 lightEye = ctx.computeLightPosition();
    const TechniqueId t = ctx.shadowParams.technique;

    const ShaderProgram *shader = &ctx.commonSceneShader;
    if (t == TechniqueId::VSM || t == TechniqueId::MSM) {
        shader = &momentsShader;
    } else if (t == TechniqueId::ESM) {
        shader = &exponentialShader;
    } else if (t == TechniqueId::EVSM) {
        shader = &exponentialMomentShader;
    }

    ctx.renderSceneFromLightPOV(*shader, lightEye, ctx.lightAt, ctx.lightUp, shadowMapWidth, shadowMapHeight, lightMVP,
                                &lightMV, &lightP);
    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);
}

void HardShadowRenderer::displaySceneFromGBuffer(AppContext &ctx, const ShaderProgram &shader) {
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    const glm::vec3 lightEye = flipLightForShading(ctx.computeLightPosition());
    ShadowParams &params = ctx.shadowParams;
    params.shadowMap = params.isHardMomentOrExp() ? filterYColor.id() : shadowMapDepth.id();
    params.kernelOrder = gaussianKernelOrder;
    params.lightMVP = lightMVP;
    params.lightMV = lightMV;
    params.lightP = lightP;

    shader.use();
    glDisable(GL_LIGHTING);
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);

    ctx.configureGBufferUniforms(shader);
    if (params.isHardRevectorized()) {
        ctx.configureRevectorizationUniforms(shader);
    } else {
        ctx.configureShadowUniforms(shader);
    }

    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    ctx.configurePhongUniforms(shader, proj, view, model, lightEye, true);
    ctx.fullscreenQuad.draw(shader);
    ShaderProgram::unbind();
}

void HardShadowRenderer::renderShadowMap(AppContext &ctx) {
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    shadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    displaySceneFromLightPOV(ctx);
    Framebuffer::unbind();
}

void HardShadowRenderer::filterShadowMap(AppContext &ctx) {
    const TechniqueId t = ctx.shadowParams.technique;
    const ShaderProgram &shader = (t == TechniqueId::VSM || t == TechniqueId::MSM || t == TechniqueId::EVSM)
                                      ? gaussianFilterShader
                                      : logGaussianFilterShader;

    filterXFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.configureSeparableFilterUniforms(shader, gaussianKernel, true, false);
    ctx.fullscreenQuad.drawTexture(shader, shadowMapColor.id(), ctx.windowWidth, ctx.windowHeight, true);
    Framebuffer::unbind();

    filterYFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.configureSeparableFilterUniforms(shader, gaussianKernel, false, true);
    ctx.fullscreenQuad.drawTexture(shader, filterXColor.id(), ctx.windowWidth, ctx.windowHeight, true);
    Framebuffer::unbind();

    filterYColor.generateMipmap();
}

void HardShadowRenderer::computeHardShadows(AppContext &ctx) {
    using enum TechniqueId;
    const TechniqueId t = ctx.shadowParams.technique;

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    hardShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (t == ConservativeSMSR) {
        displaySceneFromGBuffer(ctx, conservativeRbsmShader);
    } else if (t == NonConservativeSMSR || t == RPCFPlusSMSR || t == EDTSM) {
        displaySceneFromGBuffer(ctx, nonConservativeRbsmShader);
    } else if (t == RSMSS || t == RPCFPlusRSMSS) {
        displaySceneFromGBuffer(ctx, filteredRbsmShader);
    } else {
        displaySceneFromGBuffer(ctx, shadowMappingShader);
    }
    Framebuffer::unbind();
}

#ifdef RTS_HAS_CUDA
void HardShadowRenderer::filterHardShadowsUsingEDT(AppContext &ctx) {
    ensureCudaInitialized(ctx);

    const ShadowParams &params = ctx.shadowParams;
    pbaCudaBindTexture(cudaResources.data());
    pba2DVoronoiDiagram(16, 16, 16);
    pbaNormalizeEDT(gpuNormalizedEDTImage, static_cast<float>(params.penumbraSize) / 5.0f, params.shadowIntensity);
    pbaCudaUnbindTexture(cudaResources.data());

    const glm::vec3 lightEye = flipLightForShading(ctx.computeLightPosition());
    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));

    // Remove skeleton artifacts using screen-space Gaussian blur
    filterXFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.configureSeparableFilterUniforms(meanFilterShader, gaussianKernelOrder, true, false, params.shadowIntensity);
    ctx.configurePhongUniforms(meanFilterShader, proj, view, model, lightEye, true);
    ctx.configureGBufferUniforms(meanFilterShader);
    ctx.configureLinearizationUniforms(meanFilterShader);
    ctx.fullscreenQuad.drawTexture(meanFilterShader, hardShadowColor.id(), ctx.windowWidth, ctx.windowHeight, true);
    Framebuffer::unbind();

    hardShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.configureSeparableFilterUniforms(meanFilterShader, gaussianKernelOrder, false, true, params.shadowIntensity);
    ctx.configurePhongUniforms(meanFilterShader, proj, view, model, lightEye, true);
    ctx.configureGBufferUniforms(meanFilterShader);
    ctx.configureLinearizationUniforms(meanFilterShader);
    ctx.fullscreenQuad.drawTexture(meanFilterShader, filterXColor.id(), ctx.windowWidth, ctx.windowHeight, true);
    Framebuffer::unbind();
}
#endif

void HardShadowRenderer::render(AppContext &ctx) {
    ensureInitialized(ctx);

    ShadowParams &params = ctx.shadowParams;
    params.shadowIntensity = ctx.shadowIntensity;
    params.penumbraSize = ctx.penumbraSize;

    renderShadowMap(ctx);
    if (params.isHardMomentOrExp()) {
        filterShadowMap(ctx);
    }

    const glm::vec3 shadingLightEye = flipLightForShading(ctx.computeLightPosition());
    ctx.renderGBuffer(shadingLightEye);
    computeHardShadows(ctx);
#ifdef RTS_HAS_CUDA
    if (params.technique == TechniqueId::EDTSM) {
        filterHardShadowsUsingEDT(ctx);
    }
#endif
    ctx.renderDeferredShading(hardShadowColor.id(), shadingLightEye);
}

void HardShadowRenderer::adjustGaussianKernelOrder(int delta) {
    if (const int nextOrder = gaussianKernelOrder + delta; nextOrder >= 3) {
        gaussianKernelOrder = nextOrder;
        gaussianKernel = buildGaussianKernel(gaussianKernelOrder);
    }
}

void HardShadowRenderer::cleanup() {
#ifdef RTS_HAS_CUDA
    if (std::exchange(cudaInitialized, false)) {
        for (cudaGraphicsResource_t &res : cudaResources) {
            if (res != nullptr) {
                cudaGraphicsUnregisterResource(std::exchange(res, nullptr));
            }
        }
        if (gpuNormalizedEDTImage != nullptr) {
            cudaFree(std::exchange(gpuNormalizedEDTImage, nullptr));
        }
    }
#endif

    if (std::exchange(initialized, false)) {
        shadowMappingShader.reset();
        momentsShader.reset();
        exponentialShader.reset();
        exponentialMomentShader.reset();
        gaussianFilterShader.reset();
        logGaussianFilterShader.reset();
        meanFilterShader.reset();
        conservativeRbsmShader.reset();
        nonConservativeRbsmShader.reset();
        filteredRbsmShader.reset();

        shadowFBO.reset();
        filterXFBO.reset();
        filterYFBO.reset();
        hardShadowFBO.reset();

        shadowMapDepth.reset();
        shadowMapColor.reset();
        filterXDepth.reset();
        filterXColor.reset();
        filterYDepth.reset();
        filterYColor.reset();
        hardShadowDepth.reset();
        hardShadowColor.reset();
        positionMapColor.reset();

        gaussianKernel.clear();
    }
}
