#ifndef SHADOW_VOLUMES_RENDERER_H
#define SHADOW_VOLUMES_RENDERER_H

#include <array>
#include <cstdint>
#include <vector>
#include <GL/glew.h>
#include <glm/glm.hpp>
#include "AppContext.h"
#include "CCShadowVolumesPipeline.h"
#include "GLResources.h"
#include "PerTriangleHSVPipeline.h"
#include "ZPPlusPipeline.h"

class ShadowVolumesRenderer {
  public:
    void selectTechnique(AppContext &ctx, TechniqueId technique);
    void ensureInitialized(AppContext &ctx);
    void render(AppContext &ctx);
    void cleanup();

  private:
    struct BvhNode {
        glm::vec3 minBounds{0.0f};
        int leftChild = -1;
        glm::vec3 maxBounds{0.0f};
        int rightChild = -1;
        std::uint32_t triBegin = 0;
        std::uint32_t triEnd = 0;
    };

    void buildAdjacencyAndBvh(const Mesh &mesh);
    void refitBvh(const Mesh &mesh) noexcept;
    void ensureStencilTarget(int width, int height);
    [[nodiscard]] bool isCameraNearPlaneOutsideShadowVolumes(const glm::mat4 &mvp,
                                                             const glm::vec3 &lightObj) const noexcept;

    ShaderProgram phongShader;
    ShaderProgram extrudeZPassShader;
    ShaderProgram extrudeZFailShader;

    GLuint adjacencyVao = 0;
    GLuint positionVbo = 0;
    GLuint adjacencyEbo = 0;
    GLsizei adjacencyIndexCount = 0;

    GLuint stencilFbo = 0;
    GLuint depthStencilTex = 0;
    GLuint depthViewTex = 0;
    int stencilWidth = 0;
    int stencilHeight = 0;

    std::vector<BvhNode> bvhNodes;
    std::vector<std::array<std::uint32_t, 3>> bvhTris;
    CCShadowVolumesPipeline ccPipeline;
    PerTriangleHSVPipeline pthsvPipeline;
    ZPPlusPipeline zpPlusPipeline;
    TechniqueId activeTechnique = TechniqueId::ShadowVolumes;
    bool initialized = false;
};

#endif
