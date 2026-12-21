#ifndef HARD_SHADOW_RENDERER_H
#define HARD_SHADOW_RENDERER_H

#include <array>
#include <cstdint>
#include <memory>
#include <GL/glew.h>
#include "Apps/AppContext.h"
#include "Filter.h"
#ifdef RTS_HAS_CUDA
#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#endif

enum class HardShadowTechnique : std::uint8_t {
    TraditionalSM,
    BilinearPCF,
    TricubicPCF,
    VSM,
    ESM,
    EVSM,
    MSM,
    ConservativeSMSR,
    NonConservativeSMSR,
    RSMSS,
    RPCFPlusSMSR,
    RPCFPlusRSMSS,
    EDTSM
};

class HardShadowRenderer {
  public:
    void ensureInitialized(AppContext &ctx);
    void selectTechnique(AppContext &ctx, HardShadowTechnique technique);
    void render(AppContext &ctx);
    void adjustGaussianKernelOrder(int delta);
    [[nodiscard]] int getGaussianKernelOrder() const;
    void cleanup();

  private:
#ifdef RTS_HAS_CUDA
    void ensureCudaInitialized(AppContext &ctx);
    void filterHardShadowsUsingEDT(AppContext &ctx);
#endif
    void displaySceneFromLightPOV(AppContext &ctx);
    void displaySceneFromCameraPOV(AppContext &ctx, GLuint shader);
    void displaySceneFromGBuffer(AppContext &ctx, GLuint shader);
    void renderShadowMap(AppContext &ctx);
    void renderGBuffer(AppContext &ctx);
    void filterShadowMap(AppContext &ctx);
    void computeHardShadows(AppContext &ctx);
    void shadeScene(AppContext &ctx);

    int shadowMapWidth = 512 * 4;
    int shadowMapHeight = 512 * 4;

    std::unique_ptr<Filter> gaussianFilter;
    std::array<GLuint, 20> textures = {};
    std::array<GLuint, 10> frameBuffer = {};

    glm::mat4 lightMVP{1.0f};
    glm::mat4 lightMV{1.0f};
    glm::mat4 lightP{1.0f};

    GLuint shadowMappingShader = 0;
    GLuint momentsShader = 0;
    GLuint exponentialShader = 0;
    GLuint exponentialMomentShader = 0;
    GLuint gaussianFilterShader = 0;
    GLuint logGaussianFilterShader = 0;
    GLuint meanFilterShader = 0;
    GLuint morphologyFilterShader = 0;
    GLuint conservativeRbsmShader = 0;
    GLuint nonConservativeRbsmShader = 0;
    GLuint filteredRbsmShader = 0;

    bool initialized = false;

#ifdef RTS_HAS_CUDA
    std::array<cudaGraphicsResource_t, 2> cudaResources = {};
    float *gpuNormalizedEDTImage = nullptr;
    bool cudaInitialized = false;
#endif
};

#endif
