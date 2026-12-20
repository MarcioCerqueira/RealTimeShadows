#ifndef SCENELOADER_H
#define SCENELOADER_H

#include <string>
#include "glm/glm.hpp"
#include "Scene/Mesh.h"

class SceneLoader {
  public:
    SceneLoader(std::string filename, Mesh &mesh);

    void load();

    const glm::vec3 &getCameraPosition() const { return cameraPosition; }
    const glm::vec3 &getCameraAt() const { return cameraAt; }
    const glm::vec3 &getLightPosition() const { return lightPosition; }
    const glm::vec3 &getLightAt() const { return lightAt; }
    float getDepthThreshold() const { return depthThreshold; }
    float getHSMAlpha() const { return HSMAlpha; }
    float getHSMBeta() const { return HSMBeta; }

  private:
    std::string filename;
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
