#ifndef SPSM_PIPELINE_H
#define SPSM_PIPELINE_H

#include <cstdint>
#include <GL/glew.h>
#include "AppContext.h"
#include "GLResources.h"

class SPSMPipeline {
  public:
    SPSMPipeline() = default;
    ~SPSMPipeline();

    SPSMPipeline(const SPSMPipeline &) = delete;
    SPSMPipeline &operator=(const SPSMPipeline &) = delete;
    SPSMPipeline(SPSMPipeline &&) = delete;
    SPSMPipeline &operator=(SPSMPipeline &&) = delete;

    void ensureInitialized(AppContext &ctx);
    void render(AppContext &ctx);
    void cleanup() noexcept;

  private:
    void uploadStaticMesh(const Mesh &mesh);
    void ensureLightResources();
    void ensureResolutionResources(int width, int height);

    bool initialized = false;
    bool hasNvConservativeRaster = false;
    int shadowMapSize = 2048;
    int cachedWidth = 0;
    int cachedHeight = 0;
    std::uint32_t maxBoundaryPixels = 0u;
    std::uint32_t numTriangles = 0u;
    float rayBias = 1e-4f;

    ShaderProgram boundsShader;
    ShaderProgram finalizeFrustumShader;
    ShaderProgram stdLightPassShader;
    ShaderProgram consLightPassShader;
    ShaderProgram resolveFastShader;
    ShaderProgram resolveBoundaryShader;

    GLuint spsmParamsBuf = 0u;
    GLuint scenePositionsBuf = 0u;
    GLuint sceneIndicesBuf = 0u;
    GLuint boundaryPixelsBuf = 0u;

    GLuint spsmStdDepthTex = 0u;
    GLuint spsmStdTriIdTex = 0u;
    GLuint spsmStdFBO = 0u;

    GLuint spsmConsDepthTex = 0u;
    GLuint spsmConsTriIdTex = 0u;
    GLuint spsmConsFBO = 0u;

    GLuint emptyVao = 0u;
};

#endif
