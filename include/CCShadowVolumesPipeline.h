#ifndef CC_SHADOW_VOLUMES_PIPELINE_H
#define CC_SHADOW_VOLUMES_PIPELINE_H

#include <array>
#include <cstdint>
#include <vector>
#include <GL/glew.h>
#include <glm/glm.hpp>
#include "AppContext.h"
#include "GLResources.h"

struct WeldedAdjacencyData {
    std::vector<std::array<std::uint32_t, 3>> validTris;
    std::vector<std::uint32_t> adjOpp;               // validTris.size() * 3
    std::vector<std::uint32_t> adjTri;               // validTris.size() * 3, 0xFFFFFFFFu = boundary
    std::vector<std::uint8_t> triHasNonManifoldEdge; // validTris.size(), 1 if any edge has degree != 2
};

[[nodiscard]] WeldedAdjacencyData buildWeldedAdjacency(const Mesh &mesh);

class CCShadowVolumesPipeline {
  public:
    void ensureInitialized(const Mesh &mesh);
    void renderShadowVolumes(AppContext &ctx, GLuint stencilFbo, GLuint cameraDepthViewTex, const glm::vec3 &lightWorld,
                             const glm::mat4 &view, const glm::mat4 &model, const glm::mat4 &mvp,
                             const glm::vec3 &lightObj, bool useZPass);
    void cleanup();

  private:
    struct GpuCluster {
        glm::vec4 minBounds{0.0f};
        glm::vec4 maxBounds{0.0f};
        std::uint32_t triBegin = 0;
        std::uint32_t triCount = 0;
        std::uint32_t pad0 = 0;
        std::uint32_t pad1 = 0;
    };

    struct GpuClusterTri {
        std::array<std::uint32_t, 4> vAndOpp0{};
        std::array<std::uint32_t, 4> oppAndAdj{};
        std::array<std::uint32_t, 4> adj2AndPad{};
    };

    void buildClustersAndBuffers(const Mesh &mesh);
    void createTargets();

    ShaderProgram lightHiZShader;
    ShaderProgram receiverBoundsShader;
    ShaderProgram receiverHiZShader;
    ShaderProgram sliceHiZShader;
    ShaderProgram cullClampShader;
    ShaderProgram extrudeShader;
    ShaderProgram drawShader;

    GLuint vertexPosBuffer = 0;
    GLuint clusterTrisBuffer = 0;
    GLuint clustersBuffer = 0;
    GLuint clusterStatesBuffer = 0;
    GLuint activeClusterIdsBuffer = 0;
    GLuint extrudeDispatchBuffer = 0;
    GLuint drawCmdBuffer = 0;
    GLuint outVerticesBuffer = 0;
    GLuint recvMaxZBitsBuffer = 0;
    GLuint sliceMaxZBitsBuffer = 0;
    GLuint emptyVao = 0;

    GLuint lightDepthFbo = 0;
    GLuint lightDepthTex = 0;
    GLuint lightHiZTex = 0;
    GLuint receiverHiZTex = 0;
    GLuint sliceHiZTex = 0;

    std::uint32_t clusterCount = 0;
    std::uint32_t maxVertexCapacity = 0;
    bool initialized = false;
};

#endif
