#include "Apps/AppContext.h"

#include <algorithm>
#include <iostream>
#include <utility>
#include "Viewers/shader.h"
#ifdef RTS_HAS_CUDA
#include <cuda_runtime_api.h>
#include "EDT/pba2D.h"
#endif

void AppContext::initCommonResources(const std::string &configurationFile) {
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glShadeModel(GL_SMOOTH);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    if (sceneVBO[0] == 0) {
        glGenBuffers(static_cast<GLsizei>(sceneVBO.size()), sceneVBO.data());
    }
    if (sceneTextures[0] == 0) {
        glGenTextures(static_cast<GLsizei>(sceneTextures.size()), sceneTextures.data());
    }

    scene = std::make_unique<Mesh>();
    sceneLoader = std::make_unique<SceneLoader>(configurationFile, *scene);
    sceneLoader->load();
    std::cout << scene->getNumberOfTriangles() << " triangles" << '\n';

    cameraEye = sceneLoader->getCameraPosition();
    cameraAt = sceneLoader->getCameraAt();
    cameraUp = glm::vec3(0.0f, 0.0f, 1.0f);
    lightAt = sceneLoader->getLightAt();
    lightUp = glm::vec3(0.0f, 0.0f, 1.0f);

    textureViewer.loadQuad();

    if (scene->textureFromImage()) {
        const auto &sceneImages = scene->getTextures();
        const size_t texCount = std::min(sceneImages.size(), sceneTextures.size());
        for (size_t num = 0; num < texCount; num++) {
            textureViewer.loadRGBTexture(sceneImages[num].getData(), sceneTextures[num], sceneImages[num].getWidth(),
                                         sceneImages[num].getHeight());
        }
    }

    commonSceneShader = loadShaderProgram("Shaders/Common/Scene");
    commonGBufferShader = loadShaderProgram("Shaders/Common/GBuffer");
    commonPhongShadingShader = loadShaderProgram("Shaders/Common/PhongShading");
}

glm::vec3 AppContext::computeLightPosition() const {
    glm::vec3 lightEye = sceneLoader->getLightPosition() + lightTranslationVector;

    if (animationOn) {
        lightEye = glm::mat3(glm::rotate(animation / 10.0f, glm::vec3(0.0f, 1.0f, 0.0f))) * lightEye;
    }

    return lightEye;
}

glm::mat4 AppContext::applySceneTransform(const glm::mat4 &baseModel) const {
    glm::mat4 model = baseModel;
    model *= glm::translate(translationVector);
    model *= glm::rotate(rotationAngles[0], glm::vec3(1.0f, 0.0f, 0.0f));
    model *= glm::rotate(rotationAngles[1], glm::vec3(0.0f, 1.0f, 0.0f));
    model *= glm::rotate(rotationAngles[2], glm::vec3(0.0f, 0.0f, 1.0f));
    return model;
}

void AppContext::drawSceneMesh(const glm::vec3 &lightPos) {
    const glm::mat4 projection = geometryViewer.getProjectionMatrix();
    const glm::mat4 view = geometryViewer.getViewMatrix();
    const glm::mat4 model = applySceneTransform(geometryViewer.getModelMatrix());

    geometryViewer.setProjectionMatrix(projection);
    geometryViewer.setViewMatrix(view);
    geometryViewer.setModelMatrix(model);
    geometryViewer.configurePhong(lightPos, cameraEye);

    geometryViewer.loadVBOs(sceneVBO, *scene);
    geometryViewer.drawMesh(sceneVBO, *scene, sceneTextures);
}

void AppContext::resetAllShadowParams() {
    // Hard shadow mapping flags
    shadowParams.tricubicPCF = false;
    shadowParams.bilinearPCF = false;
    shadowParams.VSM = false;
    shadowParams.ESM = false;
    shadowParams.EVSM = false;
    shadowParams.MSM = false;
    shadowParams.naive = false;
    shadowParams.SMSR = false;
    shadowParams.RPCFPlusSMSR = false;
    shadowParams.RSMSS = false;
    shadowParams.RPCFPlusRSMSS = false;
    shadowParams.EDTSM = false;
    shadowParams.conservative = false;

    // Soft shadow mapping flags
    shadowParams.renderFromCamera = false;
    shadowParams.renderFromGBuffer = false;
    shadowParams.monteCarlo = false;
    shadowParams.adaptiveSampling = false;
    shadowParams.adaptiveSamplingLowerAccuracy = false;
    shadowParams.revectorizationBasedAdaptiveSampling = false;
    shadowParams.quadTreeEvaluation = false;
    shadowParams.revectorizationBasedQuadTreeEvaluation = false;
    shadowParams.RPCF = false;
    shadowParams.PCSS = false;
    shadowParams.SAVSM = false;
    shadowParams.VSSM = false;
    shadowParams.ESSM = false;
    shadowParams.MSSM = false;
    shadowParams.RBSSM = false;
    shadowParams.EDTSSM = false;
    shadowParams.SSPCSS = false;
    shadowParams.SSABSS = false;
    shadowParams.SSSM = false;
    shadowParams.SSRBSSM = false;
    shadowParams.SSEDTSSM = false;
    shadowParams.SAT = false;

    // Texture usage flags and cached handles
    shadowParams.useHardShadowMap = false;
    shadowParams.useSoftShadowMap = false;
    shadowParams.usePartialAverageBlockerDepthMap = false;
    shadowParams.useHierarchicalShadowMap = false;
    shadowParams.softShadowMap = 0;

    // Reset cached normal matrix when switching pipelines
    geometryViewer.normalMatrix = glm::mat3(1.0f);
    geometryViewer.hasNormalMatrixBeenSet = false;
}

void AppContext::ensureCudaPbaInitialized() {
#ifdef RTS_HAS_CUDA
    if (!cudaPbaInitialized) {
        cudaSetDevice(0);
        pba2DInitialization(windowWidth, windowHeight);
        cudaPbaInitialized = true;
    }
#endif
}

void AppContext::cleanup() {
#ifdef RTS_HAS_CUDA
    if (std::exchange(cudaPbaInitialized, false)) {
        pba2DDeinitialization();
    }
#endif

    textureViewer.cleanup();

    deleteShaderProgram(commonSceneShader);
    deleteShaderProgram(commonGBufferShader);
    deleteShaderProgram(commonPhongShadingShader);
    auto deleteHandles = [](auto &handles, auto deleter) {
        if (handles[0] != 0) {
            deleter(static_cast<GLsizei>(handles.size()), handles.data());
            handles.fill(0);
        }
    };
    deleteHandles(sceneVBO, glDeleteBuffers);
    deleteHandles(sceneTextures, glDeleteTextures);

    scene.reset();
    sceneLoader.reset();
}
