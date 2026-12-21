#include "Scene/LightSource/QuadTreeLightSource.h"

#include <ranges>

namespace {

constexpr int powerOfTwo(int exponent) noexcept {
    if (exponent <= 0) {
        return 1;
    }
    return 1 << exponent;
}

constexpr float computeLevelWeight(int level) noexcept {
    const float side = static_cast<float>(powerOfTwo(level)) + 1.0f;
    return 1.0f / (side * side);
}

} // namespace

QuadTreeLightSource::QuadTreeLightSource(const QuadTreeLightSource &parent, const glm::vec3 &referenceSampleEye,
                                         const glm::vec3 &referenceSampleAt)
    : referenceSampleEye(referenceSampleEye), referenceSampleAt(referenceSampleAt), level(parent.getLevel() + 1) {
    setUp(parent.getUp());
    setSize(parent.getSize());
    weight = computeLevelWeight(level);
    configureLeafNodes();
}

QuadTreeLightSource::QuadTreeLightSource(const LightSource &lightSource) : level(0), weight(0.25f) {
    setEye(lightSource.getEye());
    setAt(lightSource.getAt());
    setUp(lightSource.getUp());
    setSize(lightSource.getSize());
    configureLeafNodes();
}

void QuadTreeLightSource::buildFirstLevel() {
    level = 0;
    weight = 0.25f;
    configureLeafNodes();
    updateReferenceSamples(getEye(), getAt());
}

void QuadTreeLightSource::condense() {
    hasChildren = false;
    for (auto &node : nodes) {
        node.reset();
    }
}

void QuadTreeLightSource::configureLeafNodes() {
    hasChildren = false;
    for (auto &node : nodes) {
        node.reset();
    }
}

void QuadTreeLightSource::subdivide() {
    for (auto [index, node] : std::views::enumerate(nodes)) {
        const glm::vec3 childNodeEye = computeReferenceSamples(referenceSampleEye, static_cast<int>(index));
        const glm::vec3 childNodeAt = computeReferenceSamples(referenceSampleAt, static_cast<int>(index));
        node = std::make_unique<QuadTreeLightSource>(*this, childNodeEye, childNodeAt);
    }

    hasChildren = true;
}

glm::vec3 QuadTreeLightSource::getEye(int sampleIndex) const {
    return computeUniformSamples(referenceSampleEye, sampleIndex);
}

glm::vec3 QuadTreeLightSource::getAt(int sampleIndex) const {
    return computeUniformSamples(referenceSampleAt, sampleIndex);
}

glm::vec3 QuadTreeLightSource::computeUniformSamples(glm::vec3 sample, int sampleIndex) const {
    const int div = powerOfTwo(level + 1);
    const float step = static_cast<float>(getSize()) / static_cast<float>(div);
    const int col = sampleIndex % 2;
    const int row = sampleIndex / 2;

    sample[0] += -step + (2.0f * step * static_cast<float>(col));
    sample[1] += -step + (2.0f * step * static_cast<float>(row));

    return sample;
}

glm::vec3 QuadTreeLightSource::computeReferenceSamples(glm::vec3 sample, int sampleIndex) const {
    const int div = powerOfTwo(level + 2);
    const float step = static_cast<float>(getSize()) / static_cast<float>(div);
    const int col = sampleIndex % 2;
    const int row = sampleIndex / 2;

    sample[0] += -step + (2.0f * step * static_cast<float>(col));
    sample[1] += -step + (2.0f * step * static_cast<float>(row));

    return sample;
}

void QuadTreeLightSource::updateReferenceSamples(const glm::vec3 &referenceSampleEye,
                                                 const glm::vec3 &referenceSampleAt) {
    this->referenceSampleEye = referenceSampleEye;
    this->referenceSampleAt = referenceSampleAt;

    if (hasChildren) {
        for (const auto &[index, node] : std::views::enumerate(nodes)) {
            const glm::vec3 childNodeEye = computeReferenceSamples(referenceSampleEye, static_cast<int>(index));
            const glm::vec3 childNodeAt = computeReferenceSamples(referenceSampleAt, static_cast<int>(index));
            node->updateReferenceSamples(childNodeEye, childNodeAt);
        }
    }
}
