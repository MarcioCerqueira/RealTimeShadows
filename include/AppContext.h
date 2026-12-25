#ifndef APP_CONTEXT_H
#define APP_CONTEXT_H

#include <filesystem>
#include <memory>
#include <span>
#include <vector>
#include <GL/glew.h>
#include <glm/glm.hpp>
#include "Pba2DCompute.h"
#include "SceneLoader.h"
#include "Mesh.h"
#include "GLResources.h"
#include "ShadowParams.h"

[[nodiscard]] inline glm::vec3 worldToEyeLightPos(const glm::mat4 &view, const glm::vec3 &worldLightPos) noexcept {
    return glm::vec3(view * glm::vec4(worldLightPos, 1.0f));
}

[[nodiscard]] glm::mat4 makeBiasMatrix() noexcept;
[[nodiscard]] glm::vec4 msmFarPlaneClearValue() noexcept;

struct AppContext {
    int windowWidth = 1280;
    int windowHeight = 720;
    GLuint outputFBO = 0;

    float fov = 45.0f;
    float zNear = 1.0f;
    float zFar = 1000.0f;

    ShadowParams shadowParams;

    std::unique_ptr<Mesh> scene;
    std::unique_ptr<SceneLoader> sceneLoader;
    MeshBuffers sceneBuffers;
    std::vector<Texture2D> sceneTextures;
    FullscreenQuad fullscreenQuad;

    // Shared G-Buffer used by both hard and soft shadow pipelines
    Texture2D gBufferDepthTex;
    Texture2D gBufferVertexTex;
    Texture2D gBufferNormalTex;
    Texture2D gBufferColorTex;
    Framebuffer gBufferFBO;

    ShaderProgram commonSceneShader;
    ShaderProgram commonDepthOnlyShader;
    ShaderProgram commonGBufferShader;
    ShaderProgram commonPhongShadingShader;

    glm::vec3 cameraEye{0.0f};
    glm::vec3 cameraAt{0.0f};
    glm::vec3 cameraUp{0.0f, 0.0f, 1.0f};
    glm::vec3 lightAt{0.0f};
    glm::vec3 lightUp{0.0f, 0.0f, 1.0f};

    glm::vec3 translationVector{0.0f};
    glm::vec3 lightTranslationVector{0.0f};
    glm::vec3 rotationAngles{0.0f};

    glm::mat3 cameraNormalMatrix{1.0f};
    bool hasCameraNormalMatrix = false;

    bool animationOn = false;
    bool stop = false;
    float animation = -1800.0f;
    int vel = 1;

    float shadowIntensity = 0.25f;
    int penumbraSize = 1;
    int blockerSearchSize = 7;

    glm::vec3 sceneMinBounds{0.0f};
    glm::vec3 sceneMaxBounds{0.0f};

    Sampler pcfSampler;
    Sampler shadowCompareNearestSampler;
    Pba2DCompute pba2D;

    void initCommonResources(const std::filesystem::path &configurationFile);
    void recomputeSceneBounds() noexcept;
    [[nodiscard]] glm::vec3 computeLightPosition() const;
    [[nodiscard]] glm::mat4 applySceneTransform(const glm::mat4 &baseModel) const;
    [[nodiscard]] glm::mat4 cameraProjectionMatrix() const;
    [[nodiscard]] glm::mat4 cameraViewMatrix() const;
    [[nodiscard]] glm::vec2 computeLightDepthBounds(const glm::mat4 &lightView, const glm::mat4 &model) const noexcept;

    void configureLinearizationUniforms(const ShaderProgram &shader) const;
    void configureMomentsUniforms(const ShaderProgram &shader) const;
    void configurePhongUniforms(const ShaderProgram &shader, const glm::mat4 &proj, const glm::mat4 &view,
                                const glm::mat4 &model, const glm::vec3 &lightPos, bool updateCameraNormalMatrix);
    void configureGBufferUniforms(const ShaderProgram &shader, GLuint optionalShadowTex = 0) const;
    void configureShadowUniforms(const ShaderProgram &shader) const;
    void configureRevectorizationUniforms(const ShaderProgram &shader) const;
    void configureSeparableFilterUniforms(const ShaderProgram &shader, std::span<const float> kernel, bool horizontal,
                                          bool vertical, float sigmaSpace = 0.0f, float sigmaColor = 0.0f) const;
    void configureSeparableFilterUniforms(const ShaderProgram &shader, int order, bool horizontal, bool vertical,
                                          float intensity = 0.0f) const;

    void renderGBuffer(const glm::vec3 &shadingLightPos);
    void renderDeferredShading(GLuint shadowIntensityTex, const glm::vec3 &shadingLightPos);
    void renderSceneFromLightPOV(const ShaderProgram &shader, const glm::vec3 &lightEye, const glm::vec3 &lightLookAt,
                                 const glm::vec3 &lightUpVec, int smWidth, int smHeight, glm::mat4 &outLightMVP,
                                 glm::mat4 *outLightMV = nullptr, glm::mat4 *outLightP = nullptr);

    void resetAllShadowParams(TechniqueId technique);
    void ensurePba2DInitialized();
    void cleanup();
};

#endif
