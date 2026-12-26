#ifndef AFSM_PIPELINE_H
#define AFSM_PIPELINE_H

#include <cstdint>
#include <GL/glew.h>
#include "AppContext.h"
#include "GLResources.h"

class AFSMPipeline {
  public:
    AFSMPipeline() = default;
    ~AFSMPipeline();

    AFSMPipeline(const AFSMPipeline &) = delete;
    AFSMPipeline &operator=(const AFSMPipeline &) = delete;
    AFSMPipeline(AFSMPipeline &&) = delete;
    AFSMPipeline &operator=(AFSMPipeline &&) = delete;

    void ensureInitialized(AppContext &ctx);
    void render(AppContext &ctx);
    void cleanup() noexcept;

  private:
    void ensureResolutionResources(int width, int height);
    void uploadStaticMesh(const Mesh &mesh);

    bool initialized = false;
    bool hasNvConservativeRaster = false;

    int cachedWidth = 0;
    int cachedHeight = 0;
    int gridSize = 0;
    std::uint32_t gridCells = 0u;
    std::uint32_t maxSamples = 0u;
    std::uint32_t visibilityWordCount = 0u;
    std::uint32_t l0Groups = 0u;
    std::uint32_t l1Groups = 0u;

    std::uint32_t numTriangles = 0u;
    std::uint32_t maxPreparedTris = 0u;
    float rayBias = 1e-4f;

    ShaderProgram boundsShader;
    ShaderProgram finalizeFrustumShader;
    ShaderProgram countCellsShader;
    ShaderProgram scanBlockShader;
    ShaderProgram scanAddShader;
    ShaderProgram scatterShader;
    ShaderProgram fillDepthShader;
    ShaderProgram prepareTrisShader;
    ShaderProgram rasterShader;
    ShaderProgram resolveShader;

    GLuint afsmParamsBuf = 0u;
    GLuint visibilityBitsBuf = 0u;
    GLuint cellCountBuf = 0u;
    GLuint cellOffsetBuf = 0u;
    GLuint cellWriteCursorBuf = 0u;
    GLuint cellMaxZBitsBuf = 0u;
    GLuint scanBlockSums1Buf = 0u;
    GLuint scanBlockOffsets1Buf = 0u;
    GLuint scanBlockSums2Buf = 0u;
    GLuint scanBlockOffsets2Buf = 0u;
    GLuint samplesBuf = 0u;
    GLuint scenePositionsBuf = 0u;
    GLuint sceneIndicesBuf = 0u;
    GLuint preparedTrisBuf = 0u;

    GLuint izbDepthTex = 0u;
    GLuint izbDepthFBO = 0u;
    GLuint emptyVao = 0u;
};

#endif
