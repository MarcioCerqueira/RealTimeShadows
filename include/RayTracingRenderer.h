#ifndef RAY_TRACING_RENDERER_H
#define RAY_TRACING_RENDERER_H

#include <memory>
#include "AppContext.h"
#include "ShadowParams.h"

class RayTracingRenderer {
  public:
    RayTracingRenderer();
    ~RayTracingRenderer();

    RayTracingRenderer(const RayTracingRenderer &) = delete;
    RayTracingRenderer &operator=(const RayTracingRenderer &) = delete;
    RayTracingRenderer(RayTracingRenderer &&) noexcept;
    RayTracingRenderer &operator=(RayTracingRenderer &&) noexcept;

    void ensureInitialized(AppContext &ctx);
    void selectTechnique(AppContext &ctx, TechniqueId technique);
    void render(AppContext &ctx);
    void cleanup();

    [[nodiscard]] static bool isSupported() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

#endif
