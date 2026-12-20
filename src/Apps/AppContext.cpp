#include "Apps/AppContext.h"

#include <stdio.h>
#include <iostream>
#include "Viewers/shader.h"
#ifdef RTS_HAS_CUDA
#include <cuda_runtime_api.h>
#include "EDT/pba2D.h"
#endif

void AppContext::initCommonResources(const char *configurationFile) {
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glShadeModel(GL_SMOOTH);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    if (sceneVBO[0] == 0) {
        glGenBuffers(5, sceneVBO);
    }
    if (sceneTextures[0] == 0) {
        glGenTextures(4, sceneTextures);
    }

    scene = new Mesh();
    sceneLoader = new SceneLoader(configurationFile, scene);
    sceneLoader->load();
    std::cout << scene->getNumberOfTriangles() << " triangles" << '\n';

    float centroid[3] = {0.0f, 0.0f, 0.0f};
    scene->computeCentroid(centroid);

    cameraEye = glm::vec3(sceneLoader->getCameraPosition()[0], sceneLoader->getCameraPosition()[1],
                          sceneLoader->getCameraPosition()[2]);
    cameraAt = glm::vec3(sceneLoader->getCameraAt()[0], sceneLoader->getCameraAt()[1], sceneLoader->getCameraAt()[2]);
    cameraUp = glm::vec3(0.0f, 0.0f, 1.0f);
    lightAt = glm::vec3(sceneLoader->getLightAt()[0], sceneLoader->getLightAt()[1], sceneLoader->getLightAt()[2]);
    lightUp = glm::vec3(0.0f, 0.0f, 1.0f);

    textureViewer.loadQuad();

    if (scene->textureFromImage()) {
        for (int num = 0; num < scene->getNumberOfTextures(); num++) {
            textureViewer.loadRGBTexture(scene->getTexture()[num]->getData(), sceneTextures, num,
                                         scene->getTexture()[num]->getWidth(), scene->getTexture()[num]->getHeight());
        }
    }

    commonSceneShader = loadShaderProgram("Shaders/Common/Scene");
    commonGBufferShader = loadShaderProgram("Shaders/Common/GBuffer");
    commonPhongShadingShader = loadShaderProgram("Shaders/Common/PhongShading");
}

glm::vec3 AppContext::computeLightPosition() const {
    glm::vec3 lightEye(sceneLoader->getLightPosition()[0] + lightTranslationVector[0],
                       sceneLoader->getLightPosition()[1] + lightTranslationVector[1],
                       sceneLoader->getLightPosition()[2] + lightTranslationVector[2]);

    if (animationOn) {
        lightEye = glm::mat3(glm::rotate(animation / 10.0f, glm::vec3(0.0f, 1.0f, 0.0f))) * lightEye;
    }

    return lightEye;
}

glm::mat4 AppContext::applySceneTransform(const glm::mat4 &baseModel) const {
    glm::mat4 model = baseModel;
    model *= glm::translate(glm::vec3(translationVector[0], translationVector[1], translationVector[2]));
    model *= glm::rotate(rotationAngles[0], glm::vec3(1.0f, 0.0f, 0.0f));
    model *= glm::rotate(rotationAngles[1], glm::vec3(0.0f, 1.0f, 0.0f));
    model *= glm::rotate(rotationAngles[2], glm::vec3(0.0f, 0.0f, 1.0f));
    return model;
}

void AppContext::drawSceneMesh(const glm::vec3 &lightPos) {
    glm::mat4 projection = geometryViewer.getProjectionMatrix();
    glm::mat4 view = geometryViewer.getViewMatrix();
    glm::mat4 model = applySceneTransform(geometryViewer.getModelMatrix());

    geometryViewer.setProjectionMatrix(projection);
    geometryViewer.setViewMatrix(view);
    geometryViewer.setModelMatrix(model);
    geometryViewer.configurePhong(lightPos, cameraEye);

    geometryViewer.loadVBOs(sceneVBO, scene);
    geometryViewer.drawMesh(sceneVBO, scene->getIndicesSize(), scene->getTextureCoordsSize(), scene->getColorsSize(),
                            scene->textureFromImage(), sceneTextures, scene->getNumberOfTextures());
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
    if (cudaPbaInitialized) {
        pba2DDeinitialization();
        cudaPbaInitialized = false;
    }
#endif

    if (commonSceneShader != 0) {
        glDeleteProgram(commonSceneShader);
        commonSceneShader = 0;
    }
    if (commonGBufferShader != 0) {
        glDeleteProgram(commonGBufferShader);
        commonGBufferShader = 0;
    }
    if (commonPhongShadingShader != 0) {
        glDeleteProgram(commonPhongShadingShader);
        commonPhongShadingShader = 0;
    }
    if (sceneVBO[0] != 0) {
        glDeleteBuffers(5, sceneVBO);
        for (GLuint &vbo : sceneVBO) {
            vbo = 0;
        }
    }
    if (sceneTextures[0] != 0) {
        glDeleteTextures(4, sceneTextures);
        for (GLuint &tex : sceneTextures) {
            tex = 0;
        }
    }

    delete scene;
    scene = nullptr;
    delete sceneLoader;
    sceneLoader = nullptr;
}
