#ifndef SHADOW_VOLUMES_RENDERER_H
#define SHADOW_VOLUMES_RENDERER_H

#include <array>
#include <memory>
#include <GL/glew.h>
#include "Apps/AppContext.h"
#include "ShadowVolume.h"

class ShadowVolumesRenderer {
  public:
    void ensureInitialized(AppContext &ctx);
    void render(AppContext &ctx);
    void cleanup();

  private:
    std::unique_ptr<ShadowVolume> shadowVolume;
    std::array<GLuint, 5> shadowVolumeVBO = {};
    GLuint phongShader = 0;
    bool initialized = false;
};

#endif
