#include "Apps/ShadowVolumesRenderer.h"

#include <utility>

namespace {

constexpr float kShadowVolumeInfinity = 100.0f;

} // namespace

void ShadowVolumesRenderer::ensureInitialized([[maybe_unused]] AppContext &ctx) {
    if (initialized) {
        return;
    }

    phongShader = ShaderProgram::load("Shaders/ShadowVolumes/Phong.vert", "Shaders/ShadowVolumes/Phong.frag");
    extrudeShader = ShaderProgram::load("Shaders/ShadowVolumes/Extrude.vert", "Shaders/ShadowVolumes/Extrude.geom",
                                        "Shaders/ShadowVolumes/Extrude.frag");
    initialized = true;
}

void ShadowVolumesRenderer::render(AppContext &ctx) {
    ensureInitialized(ctx);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    const glm::vec3 lightEye = ctx.computeLightPosition();
    const glm::vec3 shadingLightEye = flipLightForShading(lightEye);

    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    const glm::mat4 mvp = proj * view * model;

    phongShader.use();
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);

    ctx.configurePhongUniforms(phongShader, proj, view, model, shadingLightEye, false);

    // Depth pre-pass
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    ctx.sceneBuffers.draw(phongShader, *ctx.scene, ctx.sceneTextures);

    // GPU Geometry Shader stencil shadow volume pass
    glEnable(GL_STENCIL_TEST);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDepthMask(GL_FALSE);

    glStencilFunc(GL_ALWAYS, 0, 0);
    glStencilOpSeparate(GL_FRONT, GL_KEEP, GL_KEEP, GL_INCR_WRAP);
    glStencilOpSeparate(GL_BACK, GL_KEEP, GL_KEEP, GL_DECR_WRAP);

    extrudeShader.use();
    extrudeShader.setUniform("MVP", mvp);
    extrudeShader.setUniform("lightPosition", lightEye);
    extrudeShader.setUniform("infinity", kShadowVolumeInfinity);
    ctx.sceneBuffers.drawGeometryOnly();

    // Lit pass
    phongShader.use();
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glStencilFunc(GL_EQUAL, 0, 0xFF);
    ctx.sceneBuffers.draw(phongShader, *ctx.scene, ctx.sceneTextures);

    // Shadowed blended pass
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_COLOR, GL_CONSTANT_COLOR);
    glBlendColor(0.75f, 0.75f, 0.75f, 1.0f);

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
        extrudeShader.reset();
    }
}
