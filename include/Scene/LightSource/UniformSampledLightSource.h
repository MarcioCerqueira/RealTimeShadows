#ifndef UNIFORMSAMPLEDLIGHTSOURCE_H
#define UNIFORMSAMPLEDLIGHTSOURCE_H

#include "glm/glm.hpp"
#include "Scene/LightSource/LightSource.h"

class UniformSampledLightSource : public LightSource {
  public:
    UniformSampledLightSource(const LightSource &lightSource, int numberOfPointLights);

    using LightSource::getAt;
    using LightSource::getEye;

    [[nodiscard]] int getNumberOfPointLights() const { return numberOfPointLights; }
    [[nodiscard]] glm::vec3 getEye(int sampleIndex) const;
    [[nodiscard]] glm::vec3 getAt(int sampleIndex) const;

  private:
    glm::vec3 computeUniformSampling(glm::vec3 sample, int sampleIndex) const;
    int numberOfPointLights = 0;
};

#endif
