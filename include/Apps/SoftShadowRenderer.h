#ifndef SOFT_SHADOW_RENDERER_H
#define SOFT_SHADOW_RENDERER_H

#include <array>
#include <cstdint>
#include <memory>
#include <GL/glew.h>
#include "Apps/AppContext.h"
#include "Scene/LightSource/LightSource.h"
#include "Scene/LightSource/UniformSampledLightSource.h"
#include "Scene/LightSource/QuadTreeLightSource.h"
#include "Filter.h"
#ifdef RTS_HAS_CUDA
#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#endif

enum class SoftShadowTechnique : std::uint8_t {
    PCSS,
    SAVSM,
    VSSM,
    ESSM,
    MSSM,
    RBSSM,
    EDTSSM,
    SSPCSS,
    SSABSS,
    SSSM,
    SSRBSSM,
    SSEDTSSM,
    MonteCarlo,
    AdaptiveSampling,
    RBAdaptiveSampling
};

class SoftShadowRenderer {
  public:
    void ensureInitialized(AppContext &ctx);
    void selectTechnique(AppContext &ctx, SoftShadowTechnique technique);
    void render(AppContext &ctx);

    void setAdaptiveSamplingLowerAccuracy(AppContext &ctx);
    void toggleSAT(AppContext &ctx);
    void adjustKernelSize(AppContext &ctx, int delta);
    [[nodiscard]] int getQuadTreeShadowMapSamples() const { return quadTreeShadowMapSamples; }
    [[nodiscard]] glm::vec3 getLightEye(const AppContext &ctx) const;
    [[nodiscard]] glm::vec3 getLightAt(const AppContext &ctx) const;

    void cleanup();

  private:
    void ensureLightSourcesCreated(AppContext &ctx);
    void ensureAccurateSoftShadowResources(AppContext &ctx, bool needDiscontinuityArray);
#ifdef RTS_HAS_CUDA
    void ensureCudaInitialized(AppContext &ctx);
    void computeEDT(AppContext &ctx);
#endif
    void updateLight(AppContext &ctx);
    void displaySceneFromLightPOV(AppContext &ctx);
    void displaySceneFromCameraPOV(AppContext &ctx, GLuint shader);
    void displaySceneFromGBuffer(AppContext &ctx, GLuint shader);
    [[nodiscard]] std::array<int, 4> computeChildIndices(int level, int nodeIndex) const;
    bool evaluateSubAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex);
    void evaluateAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex);
    void renderSubAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex);
    void renderAreaLightSource(AppContext &ctx, QuadTreeLightSource &quadTree, int nodeIndex);
    void renderHSM(AppContext &ctx);
    void renderMonteCarlo(AppContext &ctx);
    void renderAdaptiveLightSourceSampling(AppContext &ctx);
    void renderSoftShadows(AppContext &ctx);
    void renderScreenSpaceSoftShadows(AppContext &ctx);
    void deferredShading(AppContext &ctx);

    int shadowMapWidth = 512 * 2;
    int shadowMapHeight = 512 * 2;

    std::unique_ptr<LightSource> lightSource;
    std::unique_ptr<UniformSampledLightSource> uniformSampledLightSource;
    std::unique_ptr<QuadTreeLightSource> quadTreeLightSource;
    std::unique_ptr<Filter> bilateralFilter;

    std::array<GLuint, 2> textureArray = {};
    std::array<GLuint, 30> textures = {};
    std::array<GLuint, 20> frameBuffer = {};
    GLuint queryObject = 0;

    glm::mat4 lightMVP{1.0f};

    bool depthShadowMapArrayAllocated = false;
    bool discontinuityMapArrayAllocated = false;

    std::array<std::array<bool, 17>, 17> quadTreeShadowMapIndices = {};
    std::array<std::array<int, 17>, 17> quadTreeHash = {};
    bool adaptiveSamplingFinalRendering = false;
    bool firstFrame = true;
    bool temporalCoherency = false;
    int maxLevel = 4;
    int quadTreeShadowMapSamples = 0;

    GLuint clearImageShader = 0;
    GLuint copyImageShader = 0;
    GLuint hardShadowShader = 0;
    GLuint rsmssShader = 0;
    GLuint smsrShader = 0;
    GLuint discontinuityShader = 0;
    GLuint momentShader = 0;
    GLuint exponentialShader = 0;
    GLuint satHorizontalPassShader = 0;
    GLuint satVerticalPassShader = 0;
    GLuint prepareMinMaxShader = 0;
    GLuint minMaxShader = 0;
    GLuint partialBlockerSearchShader = 0;
    GLuint partialShadowFilteringShader = 0;
    GLuint screenSpacePenumbraSizeEstimationShader = 0;
    GLuint screenSpaceSoftShadowShader = 0;
    GLuint meanFilterShader = 0;
    GLuint edgeFilterShader = 0;
    GLuint quadTreeReprojectionShader = 0;
    GLuint quadTreeEvaluationShader = 0;
    GLuint revectorizationBasedQuadTreeReprojectionShader = 0;
    GLuint plausibleSoftShadowShader = 0;
    GLuint rbssmShader = 0;
    GLuint accurateSoftShadowShader = 0;
    GLuint revectorizationBasedAccurateSoftShadowShader = 0;

    bool initialized = false;

#ifdef RTS_HAS_CUDA
    std::array<cudaGraphicsResource_t, 2> cudaResources = {};
    bool cudaInitialized = false;
#endif
};

#endif
