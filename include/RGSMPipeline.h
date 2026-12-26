#ifndef RGSM_PIPELINE_H
#define RGSM_PIPELINE_H

#include <cstdint>
#include <GL/glew.h>
#include "AppContext.h"
#include "GLResources.h"

class RGSMPipeline {
  public:
    RGSMPipeline() = default;
    ~RGSMPipeline();

    RGSMPipeline(const RGSMPipeline &) = delete;
    RGSMPipeline &operator=(const RGSMPipeline &) = delete;
    RGSMPipeline(RGSMPipeline &&) = delete;
    RGSMPipeline &operator=(RGSMPipeline &&) = delete;

    void ensureInitialized(AppContext &ctx);
    void render(AppContext &ctx);
    void cleanup() noexcept;

  private:
    void uploadStaticMesh(const Mesh &mesh);
    void ensureLightResources();

    bool initialized = false;
    int shadowMapSize = 2048;
    std::uint32_t numTriangles = 0u;
    float rayBias = 1e-4f;

    ShaderProgram boundsShader;
    ShaderProgram finalizeFrustumShader;
    ShaderProgram lightPassShader;
    ShaderProgram resolveShader;

    GLuint rgsmParamsBuf = 0u;
    GLuint scenePositionsBuf = 0u;
    GLuint sceneIndicesBuf = 0u;
    GLuint triAdjacencyBuf = 0u;

    GLuint rgsmDepthTex = 0u;
    GLuint rgsmTriIdTex = 0u;
    GLuint rgsmLightFBO = 0u;
};

#endif
