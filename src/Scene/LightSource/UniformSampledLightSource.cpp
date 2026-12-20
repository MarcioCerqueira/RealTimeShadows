#include "Scene/LightSource/UniformSampledLightSource.h"

#include <cmath>

UniformSampledLightSource::UniformSampledLightSource(const LightSource &lightSource, int numberOfPointLights)
    : numberOfPointLights(numberOfPointLights) {
    setEye(lightSource.getEye());
    setAt(lightSource.getAt());
    setUp(lightSource.getUp());
    setSize(lightSource.getSize());
}

glm::vec3 UniformSampledLightSource::getEye(int sampleIndex) const {
    return computeUniformSampling(getEye(), sampleIndex);
}

glm::vec3 UniformSampledLightSource::getAt(int sampleIndex) const {
    return computeUniformSampling(getAt(), sampleIndex);
}

glm::vec3 UniformSampledLightSource::computeUniformSampling(glm::vec3 sample, int sampleIndex) const {
    const float halfSize = static_cast<float>(getSize()) / 2.0f;
    const float factor = std::sqrt(static_cast<float>(numberOfPointLights));
    const float sampleSize = (factor - 1.0f) / 2.0f;
    const int factorInt = static_cast<int>(factor);
    const int col = sampleIndex % factorInt;
    const int row = sampleIndex / factorInt;

    sample[0] += ((static_cast<float>(col) - sampleSize) / sampleSize) * halfSize;
    sample[1] += ((static_cast<float>(row) - sampleSize) / sampleSize) * halfSize;

    return sample;
}
