#include "HardShadowRenderer.h"

#include <cmath>
#include <ranges>
#include <utility>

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

    shadowMapColor.createRGBA32F(shadowMapWidth, shadowMapHeight, GL_LINEAR);
    filterXColor.createRGBA32F(shadowMapWidth, shadowMapHeight, GL_LINEAR);
    filterYColor.createRGBA32F(shadowMapWidth, shadowMapHeight, GL_LINEAR_MIPMAP_LINEAR);
    edtFilterXColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_LINEAR);
    hardShadowColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    positionMapColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);

    shadowMapDepth.createDepth32F(shadowMapWidth, shadowMapHeight);

    shadowFBO.create(shadowMapDepth.id(), {shadowMapColor.id()}, true);
    filterXFBO.create(0, {filterXColor.id()}, true);
    filterYFBO.create(0, {filterYColor.id()}, true);
    edtFilterXFBO.create(0, {edtFilterXColor.id()}, true);
    hardShadowFBO.create(0, {hardShadowColor.id(), positionMapColor.id()}, true);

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
    glClear(GL_COLOR_BUFFER_BIT);

    const glm::vec3 lightWorld = ctx.computeLightPosition();
    ShadowParams &params = ctx.shadowParams;
    params.shadowMap = params.isHardMomentOrExp() ? filterYColor.id() : shadowMapDepth.id();
    params.shadowMapDepth = shadowMapDepth.id();
    params.kernelOrder = gaussianKernelOrder;
    params.lightMVP = lightMVP;
    params.lightMV = lightMV;
    params.lightP = lightP;

    shader.use();
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);

    ctx.configureGBufferUniforms(shader);
    if (params.isHardRevectorized()) {
        ctx.configureRevectorizationUniforms(shader);
    } else {
        ctx.configureShadowUniforms(shader);
    }

    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    ctx.configurePhongUniforms(shader, proj, view, model, lightWorld, true);
    ctx.fullscreenQuad.draw();
    ShaderProgram::unbind();
}

void HardShadowRenderer::renderShadowMap(AppContext &ctx) {
    const TechniqueId t = ctx.shadowParams.technique;
    glm::vec4 clearVal(1.0f, 1.0f, 0.0f, 1.0f);
    if (t == TechniqueId::ESM) {
        clearVal = glm::vec4(80.0f, 0.0f, 0.0f, 1.0f);
    } else if (t == TechniqueId::EVSM) {
        const float wPos = std::exp(40.0f);
        const float wNeg = -std::exp(-40.0f);
        clearVal = glm::vec4(wPos, wPos * wPos, wNeg, wNeg * wNeg);
    } else if (t == TechniqueId::MSM) {
        clearVal = msmFarPlaneClearValue();
    }

    shadowMapColor.setBorderColor(clearVal);
    filterXColor.setBorderColor(clearVal);
    filterYColor.setBorderColor(clearVal);

    glClearColor(clearVal.x, clearVal.y, clearVal.z, clearVal.w);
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
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, shadowMapWidth, shadowMapHeight);
    ctx.configureSeparableFilterUniforms(shader, gaussianKernel, true, false);
    ctx.fullscreenQuad.drawTexture(shader, shadowMapColor.id(), shadowMapWidth, shadowMapHeight, false);
    Framebuffer::unbind();

    filterYFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, shadowMapWidth, shadowMapHeight);
    ctx.configureSeparableFilterUniforms(shader, gaussianKernel, false, true);
    ctx.fullscreenQuad.drawTexture(shader, filterXColor.id(), shadowMapWidth, shadowMapHeight, false);
    Framebuffer::unbind();

    filterYColor.generateMipmap();
}

void HardShadowRenderer::computeHardShadows(AppContext &ctx) {
    using enum TechniqueId;
    const TechniqueId t = ctx.shadowParams.technique;

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    hardShadowFBO.bind();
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

void HardShadowRenderer::filterHardShadowsUsingEDT(AppContext &ctx) {
    ctx.ensurePba2DInitialized();

    const ShadowParams &params = ctx.shadowParams;
    ctx.pba2D.computeHardShadowEDT(hardShadowColor.id(), positionMapColor.id(),
                                   static_cast<float>(params.penumbraSize) * 0.1f, params.shadowIntensity, ctx.zNear,
                                   ctx.zFar);

    const glm::vec3 lightWorld = ctx.computeLightPosition();
    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));

    // Remove skeleton artifacts using screen-space separable mean blur
    edtFilterXFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.configureSeparableFilterUniforms(meanFilterShader, gaussianKernelOrder, true, false, params.shadowIntensity);
    ctx.configurePhongUniforms(meanFilterShader, proj, view, model, lightWorld, true);
    ctx.configureGBufferUniforms(meanFilterShader);
    ctx.configureLinearizationUniforms(meanFilterShader);
    ctx.fullscreenQuad.drawTexture(meanFilterShader, ctx.pba2D.outputTexture(), ctx.windowWidth, ctx.windowHeight,
                                   false);
    Framebuffer::unbind();

    hardShadowFBO.bind();
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    ctx.configureSeparableFilterUniforms(meanFilterShader, gaussianKernelOrder, false, true, params.shadowIntensity);
    ctx.configurePhongUniforms(meanFilterShader, proj, view, model, lightWorld, true);
    ctx.configureGBufferUniforms(meanFilterShader);
    ctx.configureLinearizationUniforms(meanFilterShader);
    ctx.fullscreenQuad.drawTexture(meanFilterShader, edtFilterXColor.id(), ctx.windowWidth, ctx.windowHeight, false);
    Framebuffer::unbind();
}

void HardShadowRenderer::render(AppContext &ctx) {
    ensureInitialized(ctx);

    ShadowParams &params = ctx.shadowParams;
    params.shadowIntensity = ctx.shadowIntensity;
    params.penumbraSize = ctx.penumbraSize;

    renderShadowMap(ctx);
    if (params.isHardMomentOrExp()) {
        filterShadowMap(ctx);
    }

    const glm::vec3 lightWorld = ctx.computeLightPosition();
    ctx.renderGBuffer(lightWorld);
    computeHardShadows(ctx);
    if (params.technique == TechniqueId::EDTSM) {
        filterHardShadowsUsingEDT(ctx);
    }
    ctx.renderDeferredShading(hardShadowColor.id(), lightWorld);
}

void HardShadowRenderer::adjustGaussianKernelOrder(int delta) {
    if (const int nextOrder = gaussianKernelOrder + delta; nextOrder >= 3) {
        gaussianKernelOrder = nextOrder;
        gaussianKernel = buildGaussianKernel(gaussianKernelOrder);
    }
}

void HardShadowRenderer::cleanup() {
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
        edtFilterXFBO.reset();
        hardShadowFBO.reset();

        shadowMapDepth.reset();
        shadowMapColor.reset();
        filterXColor.reset();
        filterYColor.reset();
        edtFilterXColor.reset();
        hardShadowColor.reset();
        positionMapColor.reset();

        gaussianKernel.clear();
    }
}
