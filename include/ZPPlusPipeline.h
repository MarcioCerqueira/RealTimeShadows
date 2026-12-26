#ifndef ZP_PLUS_PIPELINE_H
#define ZP_PLUS_PIPELINE_H

#include <cstdint>
#include <GL/glew.h>
#include <glm/glm.hpp>
#include "AppContext.h"
#include "GLResources.h"

class ZPPlusPipeline {
  public:
    void ensureInitialized(const Mesh &mesh);
    void renderShadowVolumes(AppContext &ctx, GLuint stencilFbo, const glm::vec3 &lightWorld, const glm::mat4 &view,
                             const glm::mat4 &model, const glm::mat4 &mvp, const glm::vec3 &lightObj);
    void cleanup() noexcept;

  private:
    struct GpuCluster {
        glm::vec4 minBounds{0.0f};
        glm::vec4 maxBounds{0.0f};
        std::uint32_t indexCount = 0;
        std::uint32_t firstIndex = 0;
        std::uint32_t isClosed = 0;
        std::uint32_t pad = 0;
    };

    struct GpuTri {
        std::uint32_t v0 = 0;
        std::uint32_t v1 = 0;
        std::uint32_t v2 = 0;
        std::uint32_t opp0 = 0;
        std::uint32_t opp1 = 0;
        std::uint32_t opp2 = 0;
        std::uint32_t isClosedOutward = 0;
        std::uint32_t pad = 0;
    };

    struct DrawElementsIndirectCommand {
        std::uint32_t count = 0;
        std::uint32_t instanceCount = 0;
        std::uint32_t firstIndex = 0;
        std::int32_t baseVertex = 0;
        std::uint32_t baseInstance = 0;
    };

    void buildSceneBuffers(const Mesh &mesh);

    ShaderProgram nearCapCullShader;
    ShaderProgram nearCapShader;
    ShaderProgram extrudeShader;
    ShaderProgram drawShader;

    GLuint positionVbo = 0;
    GLuint nearCapEbo = 0;
    GLuint nearCapVao = 0;
    GLuint clustersBuffer = 0;
    GLuint nearCapCmdsBuffer = 0;
    GLuint trisBuffer = 0;
    GLuint drawCmdBuffer = 0;
    GLuint outVerticesBuffer = 0;
    GLuint emptyVao = 0;

    std::uint32_t triCount = 0;
    std::uint32_t closedClusterCount = 0;
    std::uint32_t openClusterCount = 0;
    std::uint32_t totalClusterCount = 0;
    std::uint32_t maxVertexCapacity = 0;
    bool initialized = false;
};

#endif
