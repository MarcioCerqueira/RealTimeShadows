#ifndef SHADOW_VOLUMES_RENDERER_H
#define SHADOW_VOLUMES_RENDERER_H

#include <memory>
#include "Apps/AppContext.h"
#include "ShadowVolume.h"
#include "Viewers/GLResources.h"

class ShadowVolumesRenderer {
  public:
    void ensureInitialized(AppContext &ctx);
    void render(AppContext &ctx);
    void cleanup();

  private:
    std::unique_ptr<ShadowVolume> shadowVolume;
    MeshBuffers volumeBuffers;
    ShaderProgram phongShader;
    bool initialized = false;
};

#endif
