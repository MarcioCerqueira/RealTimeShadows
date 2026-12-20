#include "Apps/ShadowVolumesRenderer.h"

#include "Viewers/shader.h"

void ShadowVolumesRenderer::ensureInitialized(AppContext &ctx) {
    if (initialized) {
        return;
    }

    glGenBuffers(5, shadowVolumeVBO);
    shadowVolume = new ShadowVolume(100);
    shadowVolume->build(ctx.scene, ctx.computeLightPosition());
    phongShader = loadShaderProgram("Shaders/ShadowVolumes/Phong");
    initialized = true;
}

void ShadowVolumesRenderer::render(AppContext &ctx) {
    ensureInitialized(ctx);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
    glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    glm::vec3 lightEye = ctx.computeLightPosition();
    shadowVolume->update(ctx.scene, lightEye);

    glm::vec3 shadingLightEye = glm::mat3(glm::rotate(180.0f, glm::vec3(0.0f, 1.0f, 0.0f))) * lightEye;

    glUseProgram(phongShader);
    ctx.geometryViewer.setShaderProg(phongShader);

    ctx.geometryViewer.setEye(ctx.cameraEye);
    ctx.geometryViewer.setLook(ctx.cameraAt);
    ctx.geometryViewer.setUp(ctx.cameraUp);
    ctx.geometryViewer.configureAmbient(ctx.windowWidth, ctx.windowHeight);
    ctx.geometryViewer.setIsCameraViewpoint(false);

    glm::mat4 projection = ctx.geometryViewer.getProjectionMatrix();
    glm::mat4 view = ctx.geometryViewer.getViewMatrix();
    glm::mat4 model = ctx.applySceneTransform(ctx.geometryViewer.getModelMatrix());

    ctx.geometryViewer.setProjectionMatrix(projection);
    ctx.geometryViewer.setViewMatrix(view);
    ctx.geometryViewer.setModelMatrix(model);
    ctx.geometryViewer.configurePhong(shadingLightEye, ctx.cameraEye);

    // Depth pre-pass
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    ctx.geometryViewer.loadVBOs(ctx.sceneVBO, ctx.scene);
    ctx.geometryViewer.drawMesh(ctx.sceneVBO, ctx.scene->getIndicesSize(), ctx.scene->getTextureCoordsSize(),
                                ctx.scene->getColorsSize(), ctx.scene->textureFromImage(), ctx.sceneTextures,
                                ctx.scene->getNumberOfTextures());

    // Stencil shadow volume pass
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_STENCIL_TEST);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDepthMask(GL_FALSE);

    glStencilFunc(GL_ALWAYS, 0, 0);
    glStencilOpSeparate(GL_FRONT, GL_KEEP, GL_KEEP, GL_INCR_WRAP);
    glStencilOpSeparate(GL_BACK, GL_KEEP, GL_KEEP, GL_DECR_WRAP);

    Mesh *volumeData = shadowVolume->getData();
    ctx.geometryViewer.loadVBOs(shadowVolumeVBO, volumeData);
    ctx.geometryViewer.drawMesh(shadowVolumeVBO, volumeData->getIndicesSize(), volumeData->getTextureCoordsSize(),
                                volumeData->getColorsSize(), volumeData->textureFromImage(), ctx.sceneTextures,
                                volumeData->getNumberOfTextures());

    // Lit pass
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glStencilFunc(GL_EQUAL, 0, 0xFF);

    ctx.geometryViewer.loadVBOs(ctx.sceneVBO, ctx.scene);
    ctx.geometryViewer.drawMesh(ctx.sceneVBO, ctx.scene->getIndicesSize(), ctx.scene->getTextureCoordsSize(),
                                ctx.scene->getColorsSize(), ctx.scene->textureFromImage(), ctx.sceneTextures,
                                ctx.scene->getNumberOfTextures());

    // Shadowed blended pass
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_COLOR, GL_CONSTANT_COLOR);
    glBlendColor(0.75f, 0.75f, 0.75f, 1.0f);

    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glStencilFunc(GL_NOTEQUAL, 0, 0xFF);

    ctx.geometryViewer.loadVBOs(ctx.sceneVBO, ctx.scene);
    ctx.geometryViewer.drawMesh(ctx.sceneVBO, ctx.scene->getIndicesSize(), ctx.scene->getTextureCoordsSize(),
                                ctx.scene->getColorsSize(), ctx.scene->textureFromImage(), ctx.sceneTextures,
                                ctx.scene->getNumberOfTextures());

    // Restore clean GL state for other pipelines
    glDisable(GL_BLEND);
    glDisable(GL_STENCIL_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glUseProgram(0);
}

void ShadowVolumesRenderer::cleanup() {
    if (initialized) {
        if (phongShader != 0) {
            glDeleteProgram(phongShader);
            phongShader = 0;
        }
        if (shadowVolumeVBO[0] != 0) {
            glDeleteBuffers(5, shadowVolumeVBO);
            for (GLuint &vbo : shadowVolumeVBO) {
                vbo = 0;
            }
        }
        delete shadowVolume;
        shadowVolume = nullptr;
        initialized = false;
    }
}
