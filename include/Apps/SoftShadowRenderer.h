#ifndef SOFT_SHADOW_RENDERER_H
#define SOFT_SHADOW_RENDERER_H

#include <cstdint>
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
    int getQuadTreeShadowMapSamples() const { return quadTreeShadowMapSamples; }
    glm::vec3 getLightEye(const AppContext &ctx) const;
    glm::vec3 getLightAt(const AppContext &ctx) const;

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
    void computeChildIndices(int level, int nodeIndex, int *childIndex) const;
    bool evaluateSubAreaLightSource(AppContext &ctx, QuadTreeLightSource *quadTree, int nodeIndex);
    void evaluateAreaLightSource(AppContext &ctx, QuadTreeLightSource *quadTree, int nodeIndex);
    void renderSubAreaLightSource(AppContext &ctx, QuadTreeLightSource *quadTree, int nodeIndex);
    void renderAreaLightSource(AppContext &ctx, QuadTreeLightSource *quadTree, int nodeIndex);
    void renderHSM(AppContext &ctx);
    void renderMonteCarlo(AppContext &ctx);
    void renderAdaptiveLightSourceSampling(AppContext &ctx);
    void renderSoftShadows(AppContext &ctx);
    void renderScreenSpaceSoftShadows(AppContext &ctx);
    void deferredShading(AppContext &ctx);

    int shadowMapWidth = 512 * 2;
    int shadowMapHeight = 512 * 2;

    LightSource *lightSource = nullptr;
    UniformSampledLightSource *uniformSampledLightSource = nullptr;
    QuadTreeLightSource *quadTreeLightSource = nullptr;
    Filter *bilateralFilter = nullptr;

    GLuint textureArray[3] = {};
    GLuint textures[30] = {};
    GLuint frameBuffer[20] = {};
    GLuint queryObject[1] = {};

    glm::mat4 lightMVP{1.0f};

    bool depthShadowMapArrayAllocated = false;
    bool discontinuityMapArrayAllocated = false;

    bool quadTreeShadowMapIndices[17][17] = {};
    int quadTreeHash[17][17] = {};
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
    cudaGraphicsResource_t cudaResources[2] = {};
    bool cudaInitialized = false;
#endif
};

#endif
