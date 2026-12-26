#include "HardShadowRenderer.h"

#include <chrono>
#include <cmath>
#include <ranges>
#include <utility>
#include <glm/gtc/matrix_inverse.hpp>
#include "AppUtils.h"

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

bool needsCameraDepthPrePass(TechniqueId t) noexcept {
    using enum TechniqueId;
    return t == BilinearPCF || t == TricubicPCF || t == ConservativeSMSR || t == NonConservativeSMSR ||
           t == ShadowSilhouetteMaps || t == RSMSS || t == RPCFPlusSMSR || t == RPCFPlusRSMSS;
}

} // namespace

void HardShadowRenderer::ensureInitialized([[maybe_unused]] AppContext &ctx) {
    if (initialized) {
        return;
    }

    gaussianKernelOrder = 7;
    gaussianKernel = buildGaussianKernel(gaussianKernelOrder);

    shadowMapDepth.createDepth32F(shadowMapWidth, shadowMapHeight);
    shadowDepthOnlyFBO.create(shadowMapDepth.id(), {}, true);

    traditionalForwardShader =
        ShaderProgram::load("Shaders/HardShadows/ForwardShadow.vert", "Shaders/HardShadows/TraditionalSMForward.frag");
    pcfForwardShader =
        ShaderProgram::load("Shaders/HardShadows/ForwardShadow.vert", "Shaders/HardShadows/PcfForward.frag");
    conservativeRbsmForwardShader =
        ShaderProgram::load("Shaders/HardShadows/ForwardShadow.vert", "Shaders/HardShadows/RBSM/ConservativeSMSR.frag");
    nonConservativeRbsmForwardShader = ShaderProgram::load("Shaders/HardShadows/ForwardShadow.vert",
                                                           "Shaders/HardShadows/RBSM/NonConservativeSMSRForward.frag");
    filteredRbsmForwardShader =
        ShaderProgram::load("Shaders/HardShadows/ForwardShadow.vert", "Shaders/HardShadows/RBSM/FilteredRBSM.frag");

    initialized = true;
}

void HardShadowRenderer::ensureMomentResources() {
    if (momentInitialized) {
        return;
    }

    shadowMapColor.createRGBA32F(shadowMapWidth, shadowMapHeight, GL_LINEAR);
    filterXColor.createRGBA32F(shadowMapWidth, shadowMapHeight, GL_LINEAR);
    filterYColor.createRGBA32F(shadowMapWidth, shadowMapHeight, GL_LINEAR_MIPMAP_LINEAR);

    shadowFBO.create(shadowMapDepth.id(), {shadowMapColor.id()}, true);
    filterXFBO.create(0, {filterXColor.id()}, true);
    filterYFBO.create(0, {filterYColor.id()}, true);

    momentsShader = ShaderProgram::loadShadowMap("Shaders/HardShadows/ShadowMap/Moments.frag");
    exponentialShader = ShaderProgram::loadShadowMap("Shaders/HardShadows/ShadowMap/Exponential.frag");
    exponentialMomentShader = ShaderProgram::loadShadowMap("Shaders/HardShadows/ShadowMap/ExponentialMoments.frag");
    gaussianFilterShader = ShaderProgram::loadFullscreen("Shaders/HardShadows/Filter/GaussianFilter.frag");
    logGaussianFilterShader = ShaderProgram::loadFullscreen("Shaders/HardShadows/Filter/LogGaussianFilter.frag");
    momentsForwardShader =
        ShaderProgram::load("Shaders/HardShadows/ForwardShadow.vert", "Shaders/HardShadows/MomentsForward.frag");

    lastBorderTechnique.reset();
    momentInitialized = true;
}

void HardShadowRenderer::ensureEdtResources(AppContext &ctx) {
    if (edtInitialized) {
        return;
    }

    edtFilterXColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_LINEAR);
    hardShadowColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);
    positionMapColor.createRGBA32F(ctx.windowWidth, ctx.windowHeight, GL_NEAREST);

    edtFilterXFBO.create(0, {edtFilterXColor.id()}, true);
    hardShadowFBO.create(0, {hardShadowColor.id(), positionMapColor.id()}, true);

    meanFilterShader = ShaderProgram::loadFullscreen("Shaders/HardShadows/Filter/MeanFilter.frag");
    edtDeferredRbsmShader = ShaderProgram::loadFullscreen("Shaders/HardShadows/RBSM/NonConservativeSMSR.frag");

    edtInitialized = true;
}

void HardShadowRenderer::ensureSilhouetteResources(AppContext &ctx) {
    if (silhouetteInitialized) {
        return;
    }

    silhouetteMapColor.createRG16(shadowMapWidth, shadowMapHeight, GL_NEAREST);
    silhouetteMapDepth.createDepth32F(shadowMapWidth, shadowMapHeight);
    silhouetteFBO.create(silhouetteMapDepth.id(), {silhouetteMapColor.id()}, true);

    silhouetteMapShader =
        ShaderProgram::load("Shaders/HardShadows/SSM/SilhouetteMap.vert", "Shaders/HardShadows/SSM/SilhouetteMap.geom",
                            "Shaders/HardShadows/SSM/SilhouetteMap.frag");
    silhouetteForwardShader = ShaderProgram::load("Shaders/HardShadows/ForwardShadow.vert",
                                                  "Shaders/HardShadows/SSM/SilhouetteShadowForward.frag");

    silhouetteAdjacency.upload(*ctx.scene);
    silhouetteInitialized = true;
}

void HardShadowRenderer::renderSilhouetteMap(AppContext &ctx) {
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    const glm::vec3 lightPosObj = glm::vec3(glm::inverse(model) * glm::vec4(ctx.computeLightPosition(), 1.0f));

    silhouetteFBO.bind();
    glViewport(0, 0, shadowMapWidth, shadowMapHeight);
    glClearColor(0.5f, 0.5f, 0.5f, 1.0f);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);

    silhouetteMapShader.use();
    silhouetteMapShader.setUniform("lightMVP", lightMVP);
    silhouetteMapShader.setUniform("lightPosObj", lightPosObj);
    silhouetteMapShader.setUniform("shadowMapSize",
                                   glm::vec2(static_cast<float>(shadowMapWidth), static_cast<float>(shadowMapHeight)));
    silhouetteMapShader.setUniform("shadowMapStep", glm::vec2(1.0f / static_cast<float>(shadowMapWidth),
                                                              1.0f / static_cast<float>(shadowMapHeight)));
    silhouetteMapShader.bindTexture(7, "shadowMap", shadowMapDepth.id());
    glBindSampler(7, 0);

    silhouetteAdjacency.draw();

    ShaderProgram::unbind();
    Framebuffer::unbind();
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

    const ShaderProgram *shader = &ctx.commonDepthOnlyShader;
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
    params.shadowMap = shadowMapDepth.id();
    params.shadowMapDepth = shadowMapDepth.id();
    params.kernelOrder = gaussianKernelOrder;
    params.lightMVP = lightMVP;
    params.lightMV = lightMV;
    params.lightP = lightP;

    shader.use();
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);

    ctx.configureGBufferUniforms(shader);
    ctx.configureRevectorizationUniforms(shader);

    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    ctx.configurePhongUniforms(shader, proj, view, model, lightWorld, true);
    ctx.fullscreenQuad.draw();
    ShaderProgram::unbind();
}

void HardShadowRenderer::renderShadowMap(AppContext &ctx) {
    const ShadowParams &params = ctx.shadowParams;
    const TechniqueId t = params.technique;

    if (!params.isHardMomentOrExp()) {
        shadowDepthOnlyFBO.bind();
        glClear(GL_DEPTH_BUFFER_BIT);
        const glm::vec3 lightEye = ctx.computeLightPosition();
        ctx.renderSceneFromLightPOV(ctx.commonDepthOnlyShader, lightEye, ctx.lightAt, ctx.lightUp, shadowMapWidth,
                                    shadowMapHeight, lightMVP, &lightMV, &lightP);
        glDisable(GL_CULL_FACE);
        glDisable(GL_POLYGON_OFFSET_FILL);
        Framebuffer::unbind();
        return;
    }

    ensureMomentResources();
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
    if (lastBorderTechnique != t) {
        shadowMapColor.setBorderColor(clearVal);
        filterXColor.setBorderColor(clearVal);
        filterYColor.setBorderColor(clearVal);
        lastBorderTechnique = t;
    }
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
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    hardShadowFBO.bind();
    displaySceneFromGBuffer(ctx, edtDeferredRbsmShader);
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

void HardShadowRenderer::renderForward(AppContext &ctx, const glm::vec3 &lightWorld) {
    using enum TechniqueId;
    const ShadowParams &params = ctx.shadowParams;
    const TechniqueId t = params.technique;

    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    const glm::mat4 mv = view * model;
    const glm::mat4 mvp = proj * mv;
    const glm::mat3 normalMatrix = glm::inverseTranspose(glm::mat3(mv));
    const glm::mat4 biasedLightMVP = makeBiasMatrix() * lightMVP;
    const glm::vec3 eyeLightPos = worldToEyeLightPos(view, lightWorld);

    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);

    const bool useDepthPrePass = needsCameraDepthPrePass(t);
    if (useDepthPrePass) {
        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        glDepthFunc(GL_LESS);
        glDepthMask(GL_TRUE);
        ctx.commonDepthOnlyShader.use();
        ctx.commonDepthOnlyShader.setUniform("MVP", mvp);
        ctx.sceneBuffers.drawGeometryOnly();
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthFunc(GL_LEQUAL);
        glDepthMask(GL_FALSE);
    } else {
        glDepthFunc(GL_LESS);
        glDepthMask(GL_TRUE);
    }

    const ShaderProgram *shader = &traditionalForwardShader;
    if (t == BilinearPCF || t == TricubicPCF) {
        shader = &pcfForwardShader;
    } else if (params.isHardMomentOrExp()) {
        shader = &momentsForwardShader;
    } else if (t == ConservativeSMSR) {
        shader = &conservativeRbsmForwardShader;
    } else if (t == NonConservativeSMSR || t == RPCFPlusSMSR) {
        shader = &nonConservativeRbsmForwardShader;
    } else if (t == ShadowSilhouetteMaps) {
        shader = &silhouetteForwardShader;
    } else if (t == RSMSS || t == RPCFPlusRSMSS) {
        shader = &filteredRbsmForwardShader;
    }

    shader->use();
    shader->setUniform("MVP", mvp);
    shader->setUniform("MV", mv);
    shader->setUniform("normalMatrix", normalMatrix);
    shader->setUniform("lightMVP", biasedLightMVP);
    shader->setUniform("lightPosition", eyeLightPos);
    shader->setUniform("shadowIntensity", params.shadowIntensity);

    if (t == TraditionalSM) {
        shader->bindTexture(14, "shadowMapCompare", shadowMapDepth.id());
        ctx.shadowCompareNearestSampler.bind(14);
    } else if (t == BilinearPCF || t == TricubicPCF) {
        shader->bindTexture(14, "shadowMapCompare", shadowMapDepth.id());
        ctx.pcfSampler.bind(14);
        shader->setUniform("shadowMapWidth", shadowMapWidth);
        shader->setUniform("shadowMapHeight", shadowMapHeight);
        shader->setUniform("kernelOrder", gaussianKernelOrder);
        shader->setUniform("penumbraSize", params.penumbraSize);
        shader->setUniform("tricubicPCF", t == TricubicPCF);
    } else if (params.isHardMomentOrExp()) {
        shader->bindTexture(0, "shadowMap", filterYColor.id());
        glBindSampler(0, 0);
        ctx.configureLinearizationUniforms(*shader);
        ctx.configureMomentsUniforms(*shader);
        shader->setUniform("ESM", t == ESM);
        shader->setUniform("EVSM", t == EVSM);
    } else if (t == ShadowSilhouetteMaps) {
        shader->bindTexture(7, "shadowMap", shadowMapDepth.id());
        glBindSampler(7, 0);
        shader->bindTexture(8, "silhouetteMap", silhouetteMapColor.id());
        glBindSampler(8, 0);
        shader->setUniform("shadowMapWidth", shadowMapWidth);
        shader->setUniform("shadowMapHeight", shadowMapHeight);
        shader->setUniform("shadowMapStep", glm::vec2(1.0f / static_cast<float>(shadowMapWidth),
                                                      1.0f / static_cast<float>(shadowMapHeight)));
    } else {
        shader->bindTexture(7, "shadowMap", shadowMapDepth.id());
        glBindSampler(7, 0);
        shader->setUniform("shadowMapWidth", shadowMapWidth);
        shader->setUniform("shadowMapHeight", shadowMapHeight);
        shader->setUniform("shadowMapStep", glm::vec2(1.0f / static_cast<float>(shadowMapWidth),
                                                      1.0f / static_cast<float>(shadowMapHeight)));
        shader->setUniform("maxSearch", params.maxSearch);
        shader->setUniform("depthThreshold", params.depthThreshold);
        shader->setUniform("kernelOrder", gaussianKernelOrder);
        shader->setUniform("penumbraSize", params.penumbraSize);
        shader->setUniform("SMSR", t == ConservativeSMSR || t == NonConservativeSMSR);
        shader->setUniform("RSMSS", t == RSMSS);
    }

    ctx.sceneBuffers.draw(*shader, *ctx.scene, ctx.sceneTextures);

    ShaderProgram::unbind();
    glBindSampler(14, 0);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
}

void HardShadowRenderer::render(AppContext &ctx) {
    ensureInitialized(ctx);

    ShadowParams &params = ctx.shadowParams;
    params.shadowIntensity = ctx.shadowIntensity;
    params.penumbraSize = ctx.penumbraSize;

    if (params.technique == TechniqueId::AliasFreeShadowMaps) {
        afsmPipeline.ensureInitialized(ctx);
        afsmPipeline.render(ctx);
        return;
    }

    if (params.technique == TechniqueId::RGSM) {
        rgsmPipeline.ensureInitialized(ctx);
        rgsmPipeline.render(ctx);
        return;
    }

    if (params.technique == TechniqueId::SPSM) {
        spsmPipeline.ensureInitialized(ctx);
        spsmPipeline.render(ctx);
        return;
    }

    if (params.isHardMomentOrExp()) {
        const auto preStart = std::chrono::steady_clock::now();
        ctx.recomputeSceneBounds();
        const auto preEnd = std::chrono::steady_clock::now();
        recordFramePreprocessMs(std::chrono::duration<double, std::milli>(preEnd - preStart).count());
    }

    if (params.technique == TechniqueId::ShadowSilhouetteMaps) {
        ensureSilhouetteResources(ctx);
    }

    beginShadowPrepGpuTiming();
    renderShadowMap(ctx);
    if (params.technique == TechniqueId::ShadowSilhouetteMaps) {
        renderSilhouetteMap(ctx);
    } else if (params.isHardMomentOrExp()) {
        filterShadowMap(ctx);
    }
    endShadowPrepGpuTiming();

    const glm::vec3 lightWorld = ctx.computeLightPosition();
    if (params.technique == TechniqueId::EDTSM) {
        ensureEdtResources(ctx);
        ctx.renderGBuffer(lightWorld);
        computeHardShadows(ctx);
        filterHardShadowsUsingEDT(ctx);
        ctx.renderDeferredShading(hardShadowColor.id(), lightWorld);
    } else {
        renderForward(ctx, lightWorld);
    }
}

void HardShadowRenderer::adjustGaussianKernelOrder(int delta) {
    if (const int nextOrder = gaussianKernelOrder + delta; nextOrder >= 3) {
        gaussianKernelOrder = nextOrder;
        gaussianKernel = buildGaussianKernel(gaussianKernelOrder);
    }
}

void HardShadowRenderer::cleanup() {
    afsmPipeline.cleanup();
    rgsmPipeline.cleanup();
    spsmPipeline.cleanup();
    if (std::exchange(initialized, false)) {
        traditionalForwardShader.reset();
        pcfForwardShader.reset();
        momentsForwardShader.reset();
        conservativeRbsmForwardShader.reset();
        nonConservativeRbsmForwardShader.reset();
        filteredRbsmForwardShader.reset();

        momentsShader.reset();
        exponentialShader.reset();
        exponentialMomentShader.reset();
        gaussianFilterShader.reset();
        logGaussianFilterShader.reset();
        meanFilterShader.reset();
        edtDeferredRbsmShader.reset();
        silhouetteMapShader.reset();
        silhouetteForwardShader.reset();

        shadowDepthOnlyFBO.reset();
        shadowFBO.reset();
        filterXFBO.reset();
        filterYFBO.reset();
        edtFilterXFBO.reset();
        hardShadowFBO.reset();
        silhouetteFBO.reset();

        shadowMapDepth.reset();
        shadowMapColor.reset();
        filterXColor.reset();
        filterYColor.reset();
        edtFilterXColor.reset();
        hardShadowColor.reset();
        positionMapColor.reset();
        silhouetteMapColor.reset();
        silhouetteMapDepth.reset();

        silhouetteAdjacency.reset();

        gaussianKernel.clear();
        lastBorderTechnique.reset();
        momentInitialized = false;
        edtInitialized = false;
        silhouetteInitialized = false;
    }
}
