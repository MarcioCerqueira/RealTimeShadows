#ifndef HARD_SHADOW_RENDERER_H
#define HARD_SHADOW_RENDERER_H

#include <array>
#include <vector>
#include <GL/glew.h>
#include "Apps/AppContext.h"
#include "Viewers/GLResources.h"
#ifdef RTS_HAS_CUDA
#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#endif

class HardShadowRenderer {
  public:
    void ensureInitialized(AppContext &ctx);
    void selectTechnique(AppContext &ctx, TechniqueId technique);
    void render(AppContext &ctx);
    void adjustGaussianKernelOrder(int delta);
    [[nodiscard]] int getGaussianKernelOrder() const noexcept { return gaussianKernelOrder; }
    void cleanup();

  private:
#ifdef RTS_HAS_CUDA
    void ensureCudaInitialized(AppContext &ctx);
    void filterHardShadowsUsingEDT(AppContext &ctx);
#endif
    void displaySceneFromLightPOV(AppContext &ctx);
    void displaySceneFromGBuffer(AppContext &ctx, const ShaderProgram &shader);
    void renderShadowMap(AppContext &ctx);
    void filterShadowMap(AppContext &ctx);
    void computeHardShadows(AppContext &ctx);

    int shadowMapWidth = 512 * 4;
    int shadowMapHeight = 512 * 4;

    int gaussianKernelOrder = 7;
    std::vector<float> gaussianKernel;

    Texture2D shadowMapDepth;
    Texture2D shadowMapColor;
    Texture2D filterXDepth;
    Texture2D filterXColor;
    Texture2D filterYDepth;
    Texture2D filterYColor;
    Texture2D hardShadowDepth;
    Texture2D hardShadowColor;
    Texture2D positionMapColor;

    Framebuffer shadowFBO;
    Framebuffer filterXFBO;
    Framebuffer filterYFBO;
    Framebuffer hardShadowFBO;

    glm::mat4 lightMVP{1.0f};
    glm::mat4 lightMV{1.0f};
    glm::mat4 lightP{1.0f};

    ShaderProgram shadowMappingShader;
    ShaderProgram momentsShader;
    ShaderProgram exponentialShader;
    ShaderProgram exponentialMomentShader;
    ShaderProgram gaussianFilterShader;
    ShaderProgram logGaussianFilterShader;
    ShaderProgram meanFilterShader;
    ShaderProgram conservativeRbsmShader;
    ShaderProgram nonConservativeRbsmShader;
    ShaderProgram filteredRbsmShader;

    bool initialized = false;

#ifdef RTS_HAS_CUDA
    std::array<cudaGraphicsResource_t, 2> cudaResources = {};
    float *gpuNormalizedEDTImage = nullptr;
    bool cudaInitialized = false;
#endif
};

#endif
