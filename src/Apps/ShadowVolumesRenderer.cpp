#include "Apps/ShadowVolumesRenderer.h"

#include <utility>

void ShadowVolumesRenderer::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    shadowVolume = std::make_unique<ShadowVolume>(100);
    shadowVolume->build(*ctx.scene, ctx.computeLightPosition());
    phongShader = ShaderProgram::load("Shaders/ShadowVolumes/Phong.vert", "Shaders/ShadowVolumes/Phong.frag");
    initialized = true;
}

void ShadowVolumesRenderer::render(AppContext &ctx) {
    ensureInitialized(ctx);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    const glm::vec3 lightEye = ctx.computeLightPosition();
    shadowVolume->update(*ctx.scene, lightEye);
    const glm::vec3 shadingLightEye = flipLightForShading(lightEye);

    phongShader.use();
    glDisable(GL_LIGHTING);
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);

    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    ctx.configurePhongUniforms(phongShader, proj, view, model, shadingLightEye, false);

    // Depth pre-pass
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    ctx.sceneBuffers.draw(phongShader, *ctx.scene, ctx.sceneTextures);

    // Stencil shadow volume pass
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_STENCIL_TEST);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDepthMask(GL_FALSE);

    glStencilFunc(GL_ALWAYS, 0, 0);
    glStencilOpSeparate(GL_FRONT, GL_KEEP, GL_KEEP, GL_INCR_WRAP);
    glStencilOpSeparate(GL_BACK, GL_KEEP, GL_KEEP, GL_DECR_WRAP);

    const Mesh &volumeData = shadowVolume->getData();
    volumeBuffers.upload(volumeData, GL_DYNAMIC_DRAW);
    volumeBuffers.draw(phongShader, volumeData, ctx.sceneTextures);

    // Lit pass
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glStencilFunc(GL_EQUAL, 0, 0xFF);
    ctx.sceneBuffers.draw(phongShader, *ctx.scene, ctx.sceneTextures);

    // Shadowed blended pass
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_COLOR, GL_CONSTANT_COLOR);
    glBlendColor(0.75f, 0.75f, 0.75f, 1.0f);

    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glStencilFunc(GL_NOTEQUAL, 0, 0xFF);
    ctx.sceneBuffers.draw(phongShader, *ctx.scene, ctx.sceneTextures);

    // Restore clean GL state for other pipelines
    glDisable(GL_BLEND);
    glDisable(GL_STENCIL_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    ShaderProgram::unbind();
}

void ShadowVolumesRenderer::cleanup() {
    if (std::exchange(initialized, false)) {
        phongShader.reset();
        volumeBuffers.reset();
        shadowVolume.reset();
    }
}
