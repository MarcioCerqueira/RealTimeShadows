#ifndef HARD_SHADOW_RENDERER_H
#define HARD_SHADOW_RENDERER_H

#include <optional>
#include <vector>
#include <GL/glew.h>
#include "AppContext.h"
#include "AFSMPipeline.h"
#include "RGSMPipeline.h"
#include "SPSMPipeline.h"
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
    void ensureMomentResources();
    void ensureEdtResources(AppContext &ctx);
    void ensureSilhouetteResources(AppContext &ctx);
    void filterHardShadowsUsingEDT(AppContext &ctx);
    void displaySceneFromLightPOV(AppContext &ctx);
    void displaySceneFromGBuffer(AppContext &ctx, const ShaderProgram &shader);
    void renderShadowMap(AppContext &ctx);
    void renderSilhouetteMap(AppContext &ctx);
    void filterShadowMap(AppContext &ctx);
    void computeHardShadows(AppContext &ctx);
    void renderForward(AppContext &ctx, const glm::vec3 &lightWorld);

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
    Texture2D silhouetteMapColor;
    Texture2D silhouetteMapDepth;

    Framebuffer shadowDepthOnlyFBO;
    Framebuffer shadowFBO;
    Framebuffer filterXFBO;
    Framebuffer filterYFBO;
    Framebuffer edtFilterXFBO;
    Framebuffer hardShadowFBO;
    Framebuffer silhouetteFBO;

    AdjacencyMeshBuffers silhouetteAdjacency;
    AFSMPipeline afsmPipeline;
    RGSMPipeline rgsmPipeline;
    SPSMPipeline spsmPipeline;

    glm::mat4 lightMVP{1.0f};
    glm::mat4 lightMV{1.0f};
    glm::mat4 lightP{1.0f};

    ShaderProgram traditionalForwardShader;
    ShaderProgram pcfForwardShader;
    ShaderProgram momentsForwardShader;
    ShaderProgram conservativeRbsmForwardShader;
    ShaderProgram nonConservativeRbsmForwardShader;
    ShaderProgram filteredRbsmForwardShader;

    ShaderProgram momentsShader;
    ShaderProgram exponentialShader;
    ShaderProgram exponentialMomentShader;
    ShaderProgram gaussianFilterShader;
    ShaderProgram logGaussianFilterShader;

    ShaderProgram meanFilterShader;
    ShaderProgram edtDeferredRbsmShader;
    ShaderProgram silhouetteMapShader;
    ShaderProgram silhouetteForwardShader;

    std::optional<TechniqueId> lastBorderTechnique;
    bool initialized = false;
    bool momentInitialized = false;
    bool edtInitialized = false;
    bool silhouetteInitialized = false;
};

#endif
