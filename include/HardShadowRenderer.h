#ifndef HARD_SHADOW_RENDERER_H
#define HARD_SHADOW_RENDERER_H

#include <vector>
#include <GL/glew.h>
#include "AppContext.h"
#include "GLResources.h"

class HardShadowRenderer {
  public:
    void ensureInitialized(AppContext &ctx);
    void selectTechnique(AppContext &ctx, TechniqueId technique);
    void render(AppContext &ctx);
    void adjustGaussianKernelOrder(int delta);
    [[nodiscard]] int getGaussianKernelOrder() const noexcept { return gaussianKernelOrder; }
    void cleanup();

  private:
    void filterHardShadowsUsingEDT(AppContext &ctx);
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
    Texture2D filterXColor;
    Texture2D filterYColor;
    Texture2D edtFilterXColor;
    Texture2D hardShadowColor;
    Texture2D positionMapColor;

    Framebuffer shadowFBO;
    Framebuffer filterXFBO;
    Framebuffer filterYFBO;
    Framebuffer edtFilterXFBO;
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
};

#endif
