#include "ShadowVolumesRenderer.h"

#include <utility>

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

    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    const glm::vec3 lightWorld = ctx.computeLightPosition();

    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    const glm::mat4 mvp = proj * view * model;
    const glm::vec3 lightObj = glm::vec3(glm::inverse(model) * glm::vec4(lightWorld, 1.0f));

    phongShader.use();
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);

    ctx.configurePhongUniforms(phongShader, proj, view, model, lightWorld, true);
    phongShader.setUniform("shadowIntensity", ctx.shadowIntensity);

    // Depth pre-pass
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    ctx.sceneBuffers.draw(phongShader, *ctx.scene, ctx.sceneTextures);

    // GPU Geometry Shader Z-Fail (Carmack's Reverse) stencil shadow volume pass
    glEnable(GL_STENCIL_TEST);
    glDisable(GL_CULL_FACE);
    glEnable(GL_DEPTH_CLAMP);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDepthMask(GL_FALSE);
    glDepthFunc(GL_LESS);

    glStencilFunc(GL_ALWAYS, 0, 0xFF);
    glStencilOpSeparate(GL_BACK, GL_KEEP, GL_INCR_WRAP, GL_KEEP);
    glStencilOpSeparate(GL_FRONT, GL_KEEP, GL_DECR_WRAP, GL_KEEP);

    extrudeShader.use();
    extrudeShader.setUniform("MVP", mvp);
    extrudeShader.setUniform("lightPosition", lightObj);
    ctx.sceneBuffers.drawGeometryOnly();

    glDisable(GL_DEPTH_CLAMP);

    // Lit pass
    phongShader.use();
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glStencilOpSeparate(GL_FRONT, GL_KEEP, GL_KEEP, GL_KEEP);
    glStencilOpSeparate(GL_BACK, GL_KEEP, GL_KEEP, GL_KEEP);
    glStencilFunc(GL_EQUAL, 0, 0xFF);
    phongShader.setUniform("shadowFactor", 1.0f);
    ctx.sceneBuffers.draw(phongShader, *ctx.scene, ctx.sceneTextures);

    // Shadowed pass (matches deferred shadow shading intensity)
    glStencilFunc(GL_NOTEQUAL, 0, 0xFF);
    phongShader.setUniform("shadowFactor", ctx.shadowIntensity);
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
