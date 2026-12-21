#ifndef SOFT_SHADOW_RENDERER_H
#define SOFT_SHADOW_RENDERER_H

#include <array>
#include <optional>
#include <vector>
#include <GL/glew.h>
#include "Apps/AppContext.h"
#include "Scene/LightSource/QuadTreeLightSource.h"
#include "Viewers/GLResources.h"
#ifdef RTS_HAS_CUDA
#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#endif

class SoftShadowRenderer {
  public:
    void ensureInitialized(AppContext &ctx);
    void selectTechnique(AppContext &ctx, TechniqueId technique);
    void render(AppContext &ctx);

    void setAdaptiveSamplingLowerAccuracy(AppContext &ctx);
    void toggleSAT(AppContext &ctx);
    void adjustKernelSize(AppContext &ctx, int delta);
    [[nodiscard]] int getQuadTreeShadowMapSamples() const noexcept { return quadTreeShadowMapSamples; }
    [[nodiscard]] glm::vec3 getLightEye(const AppContext &ctx) const;
    [[nodiscard]] glm::vec3 getLightAt(const AppContext &ctx) const;

    void cleanup();

  private:
    void ensureLightCreated(const AppContext &ctx);
    void ensureAccurateSoftShadowResources(const AppContext &ctx, bool needDiscontinuityArray);
#ifdef RTS_HAS_CUDA
    void ensureCudaInitialized(AppContext &ctx);
    void computeEDT(AppContext &ctx);
#endif
    void updateLight(const AppContext &ctx);
    void displaySceneFromLightPOV(AppContext &ctx);
    void displaySceneFromGBuffer(AppContext &ctx, const ShaderProgram &shader);
    [[nodiscard]] std::array<int, 4> computeChildIndices(int level, int nodeIndex) const noexcept;
    bool evaluateSubAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex);
    void evaluateAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex);
    void renderSubAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex);
    void renderAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex);
    void renderHSM(AppContext &ctx);
    void renderMonteCarlo(AppContext &ctx);
    void renderAdaptiveLightSourceSampling(AppContext &ctx);
    void renderSoftShadows(AppContext &ctx);
    void renderScreenSpaceSoftShadows(AppContext &ctx);

    int shadowMapWidth = 512 * 2;
    int shadowMapHeight = 512 * 2;

    bool lightInitialized = false;
    Light light;
    Light areaLightBase;
    std::optional<QuadTreeLightSource> quadTreeLightSource;

    float bilateralSigmaSpace = 0.001f;
    float bilateralSigmaColor = 1.0f;
    std::vector<float> bilateralKernel;

    Texture2DArray depthShadowMapArray;
    Texture2DArray discontinuityMapArray;

    Texture2D shadowMapDepth;
    Texture2D shadowMapColor;
    Texture2D tempShadowMapDepth;
    Texture2D tempShadowMapColor;
    Texture2D satShadowMapDepth;
    Texture2D satShadowMapColor;
    Texture2D hierarchicalShadowMapDepth;
    Texture2D hierarchicalShadowMapColor;
    Texture2D softShadowMapDepth;
    Texture2D softShadowMapColor;
    Texture2D hardShadowMapDepth;
    Texture2D hardShadowMapColor;
    Texture2D partialBlockerDepth;
    Texture2D partialBlockerColor;
    Texture2D quadTreeReprojDepth;
    Texture2D quadTreeReprojColor;
    Texture2D tempVisibilityColor;
    Texture2D visibilityDepth;
    Texture2D visibilityColor;
    Texture2D cudaDepth;
    Texture2D cudaColor;
    Texture2D cudaPositionColor;

    Framebuffer shadowFBO;
    Framebuffer tempShadowFBO;
    Framebuffer satShadowFBO;
    Framebuffer hierarchicalShadowFBO;
    Framebuffer softShadowFBO;
    Framebuffer hardShadowFBO;
    Framebuffer partialBlockerFBO;
    Framebuffer quadTreeReprojFBO;
    Framebuffer visibilityFBO;
    Framebuffer cudaFBO;

    GLuint queryObject = 0;

    glm::mat4 lightMVP{1.0f};

    std::array<std::array<bool, 17>, 17> quadTreeShadowMapIndices = {};
    std::array<std::array<int, 17>, 17> quadTreeHash = {};
    bool adaptiveSamplingFinalRendering = false;
    bool firstFrame = true;
    bool temporalCoherency = false;
    int maxLevel = 4;
    int quadTreeShadowMapSamples = 0;

    ShaderProgram clearImageShader;
    ShaderProgram copyImageShader;
    ShaderProgram hardShadowShader;
    ShaderProgram rsmssShader;
    ShaderProgram smsrShader;
    ShaderProgram discontinuityShader;
    ShaderProgram momentShader;
    ShaderProgram exponentialShader;
    ShaderProgram satHorizontalPassShader;
    ShaderProgram satVerticalPassShader;
    ShaderProgram prepareMinMaxShader;
    ShaderProgram minMaxShader;
    ShaderProgram partialBlockerSearchShader;
    ShaderProgram partialShadowFilteringShader;
    ShaderProgram screenSpacePenumbraSizeEstimationShader;
    ShaderProgram screenSpaceSoftShadowShader;
    ShaderProgram meanFilterShader;
    ShaderProgram edgeFilterShader;
    ShaderProgram quadTreeReprojectionShader;
    ShaderProgram quadTreeEvaluationShader;
    ShaderProgram revectorizationBasedQuadTreeReprojectionShader;
    ShaderProgram plausibleSoftShadowShader;
    ShaderProgram rbssmShader;
    ShaderProgram accurateSoftShadowShader;
    ShaderProgram revectorizationBasedAccurateSoftShadowShader;

    bool initialized = false;

#ifdef RTS_HAS_CUDA
    std::array<cudaGraphicsResource_t, 2> cudaResources = {};
    bool cudaInitialized = false;
#endif
};

#endif
