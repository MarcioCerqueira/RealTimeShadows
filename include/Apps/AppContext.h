#ifndef APP_CONTEXT_H
#define APP_CONTEXT_H

#include <cstdint>
#include <GL/glew.h>
#include <GL/glut.h>
#include "Viewers/MyGLTextureViewer.h"
#include "Viewers/MyGLGeometryViewer.h"
#include "Viewers/ShadowParams.h"
#include "IO/SceneLoader.h"
#include "Scene/Mesh.h"

enum class ShadowCategory : std::uint8_t { ShadowVolumes, HardShadowMapping, SoftShadowMapping };

struct AppContext {
    int windowWidth = 1280;
    int windowHeight = 720;
    GLuint outputFBO = 0;

    MyGLTextureViewer textureViewer;
    MyGLGeometryViewer geometryViewer;
    ShadowParams shadowParams;

    Mesh *scene = nullptr;
    SceneLoader *sceneLoader = nullptr;
    GLuint sceneVBO[5] = {};
    GLuint sceneTextures[4] = {};

    GLuint commonSceneShader = 0;
    GLuint commonGBufferShader = 0;
    GLuint commonPhongShadingShader = 0;

    glm::vec3 cameraEye{0.0f};
    glm::vec3 cameraAt{0.0f};
    glm::vec3 cameraUp{0.0f, 0.0f, 1.0f};
    glm::vec3 lightAt{0.0f};
    glm::vec3 lightUp{0.0f, 0.0f, 1.0f};

    float translationVector[3] = {0.0f, 0.0f, 0.0f};
    float lightTranslationVector[3] = {0.0f, 0.0f, 0.0f};
    float rotationAngles[3] = {0.0f, 0.0f, 0.0f};

    bool animationOn = false;
    bool stop = false;
    float animation = -1800.0f;
    int vel = 1;

    float shadowIntensity = 0.25f;
    int penumbraSize = 1;
    int blockerSearchSize = 7;

    bool cudaPbaInitialized = false;

    void initCommonResources(const char *configurationFile);
    glm::vec3 computeLightPosition() const;
    glm::mat4 applySceneTransform(const glm::mat4 &baseModel) const;
    void drawSceneMesh(const glm::vec3 &lightPos);
    void resetAllShadowParams();
    void ensureCudaPbaInitialized();
    void cleanup();
};

#endif
