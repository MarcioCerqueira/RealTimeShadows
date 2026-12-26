#ifndef PER_TRIANGLE_HSV_PIPELINE_H
#define PER_TRIANGLE_HSV_PIPELINE_H

#include <cstdint>
#include <utility>
#include <vector>
#include <GL/glew.h>
#include <glm/glm.hpp>
#include "AppContext.h"
#include "GLResources.h"

class PerTriangleHSVPipeline {
  public:
    void ensureInitialized(const Mesh &mesh);
    void render(AppContext &ctx);
    void cleanup() noexcept;

  private:
    void ensureResolutionResources(int width, int height);
    void buildSceneBuffers(const Mesh &mesh);

    ShaderProgram buildClustersShader;
    ShaderProgram buildHierarchyShader;
    ShaderProgram lightHiZShader;
    ShaderProgram recvHiZShader;
    ShaderProgram cullClustersShader;
    ShaderProgram prepareTrisShader;
    ShaderProgram setupDispatchShader;
    ShaderProgram traverseL3L2Shader;
    ShaderProgram traverseL1Shader;
    ShaderProgram traverseL0Shader;
    ShaderProgram evalLeavesShader;
    ShaderProgram resolveShader;

    // Fixed / mesh-sized buffers
    GLuint paramsBuf = 0;
    GLuint scenePositionsBuf = 0;
    GLuint sceneIndicesBuf = 0;
    GLuint clustersBuf = 0;
    GLuint activeClusterIdsBuf = 0;
    GLuint preparedSVsBuf = 0;
    GLuint l2WorkQueueBuf = 0;
    GLuint l1WorkQueueBuf = 0;
    GLuint leafNodesBuf = 0;
    GLuint boundaryRecvBitsBuf = 0;

    // Resolution-sized buffers
    GLuint l0LeavesBuf = 0;
    GLuint hierNodesBuf = 0;
    GLuint fullShadowFlagsBuf = 0;
    GLuint tileListMetaBuf = 0;

    // Dual Light Hi-Z occlusion culling & tile pre-classification (1024x1024, 11 mips)
    GLuint lightDepthFbo = 0;
    GLuint lightMaxDepthTex = 0;
    GLuint lightMinDepthFbo = 0;
    GLuint lightMinDepthTex = 0;
    GLuint lightHiZTex = 0;
    // Boundary-receiver Hi-Z pyramid (256x256, 9 mips)
    GLuint boundaryRecvHiZTex = 0;

    std::vector<std::pair<glm::vec3, glm::vec3>> closedComponentBounds;

    int resWidth = 0;
    int resHeight = 0;
    std::uint32_t l0DimsX = 0;
    std::uint32_t l0DimsY = 0;
    std::uint32_t l1DimsX = 0;
    std::uint32_t l1DimsY = 0;
    std::uint32_t l2DimsX = 0;
    std::uint32_t l2DimsY = 0;
    std::uint32_t l3DimsX = 0;
    std::uint32_t l3DimsY = 0;
    std::uint32_t l0Count = 0;
    std::uint32_t l1Count = 0;
    std::uint32_t l2Count = 0;
    std::uint32_t l3Count = 0;

    std::uint32_t l1NodeOffset = 0;
    std::uint32_t l2NodeOffset = 0;
    std::uint32_t l3NodeOffset = 0;
    std::uint32_t l3FsOffset = 0;
    std::uint32_t l2FsOffset = 0;
    std::uint32_t l1FsOffset = 0;

    std::uint32_t numTriangles = 0;
    std::uint32_t clusterCount = 0;
    std::uint32_t maxPreparedSVs = 0;
    float rayBias = 1e-4f;
    bool hasNvConservativeRaster = false;
    bool initialized = false;
};

#endif
