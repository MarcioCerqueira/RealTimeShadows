#ifndef SHADOW_VOLUME_H
#define SHADOW_VOLUME_H

#include "Scene/Mesh.h"

class ShadowVolume {
  public:
    explicit ShadowVolume(int infinity);

    void build(const Mesh &scene, const glm::vec3 &lightPosition);
    void update(const Mesh &scene, const glm::vec3 &lightPosition);
    [[nodiscard]] const Mesh &getData() const { return quads; }

  private:
    Mesh quads;
    int infinity = 0;
};

#endif
