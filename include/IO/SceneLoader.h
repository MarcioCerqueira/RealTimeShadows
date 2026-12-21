#ifndef SCENELOADER_H
#define SCENELOADER_H

#include <filesystem>
#include "glm/glm.hpp"
#include "Scene/Mesh.h"

class SceneLoader {
  public:
    SceneLoader(std::filesystem::path filename, Mesh &mesh);

    void load();

    [[nodiscard]] const glm::vec3 &getCameraPosition() const { return cameraPosition; }
    [[nodiscard]] const glm::vec3 &getCameraAt() const { return cameraAt; }
    [[nodiscard]] const glm::vec3 &getLightPosition() const { return lightPosition; }
    [[nodiscard]] const glm::vec3 &getLightAt() const { return lightAt; }
    [[nodiscard]] float getDepthThreshold() const { return depthThreshold; }
    [[nodiscard]] float getHSMAlpha() const { return HSMAlpha; }
    [[nodiscard]] float getHSMBeta() const { return HSMBeta; }

  private:
    std::filesystem::path filename;
    Mesh &mesh;
    glm::vec3 cameraPosition{0.0f};
    glm::vec3 cameraAt{0.0f};
    glm::vec3 lightPosition{0.0f};
    glm::vec3 lightAt{0.0f};
    float depthThreshold = 0.0f;
    float HSMAlpha = 0.0f;
    float HSMBeta = 0.0f;
};

#endif
