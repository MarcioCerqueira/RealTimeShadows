#ifndef SHADOW_VOLUMES_RENDERER_H
#define SHADOW_VOLUMES_RENDERER_H

#include "AppContext.h"
#include "GLResources.h"

class ShadowVolumesRenderer {
  public:
    void ensureInitialized(AppContext &ctx);
    void render(AppContext &ctx);
    void cleanup();

  private:
    ShaderProgram phongShader;
    ShaderProgram extrudeShader;
    bool initialized = false;
};

#endif
