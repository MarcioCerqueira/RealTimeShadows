#ifndef SHADOW_VOLUMES_RENDERER_H
#define SHADOW_VOLUMES_RENDERER_H

#include <GL/glew.h>
#include "Apps/AppContext.h"
#include "ShadowVolume.h"

class ShadowVolumesRenderer {
  public:
    void ensureInitialized(AppContext &ctx);
    void render(AppContext &ctx);
    void cleanup();

  private:
    ShadowVolume *shadowVolume = nullptr;
    GLuint shadowVolumeVBO[5] = {};
    GLuint phongShader = 0;
    bool initialized = false;
};

#endif
