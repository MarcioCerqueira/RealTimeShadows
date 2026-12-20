#ifndef UNIFORMSAMPLEDLIGHTSOURCE_H
#define UNIFORMSAMPLEDLIGHTSOURCE_H

#include "glm/glm.hpp"
#include "Scene/LightSource/LightSource.h"

class UniformSampledLightSource : public LightSource {
  public:
    UniformSampledLightSource(const LightSource &lightSource, int numberOfPointLights);

    using LightSource::getAt;
    using LightSource::getEye;

    int getNumberOfPointLights() const { return numberOfPointLights; }
    glm::vec3 getEye(int sampleIndex) const;
    glm::vec3 getAt(int sampleIndex) const;

  private:
    glm::vec3 computeUniformSampling(glm::vec3 sample, int sampleIndex) const;
    int numberOfPointLights = 0;
};

#endif
