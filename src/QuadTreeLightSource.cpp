#include "QuadTreeLightSource.h"

#include <cmath>
#include <ranges>

namespace {

struct TangentBasis {
    glm::vec3 right;
    glm::vec3 up;
};

TangentBasis computeLightTangentBasis(const glm::vec3 &eye, const glm::vec3 &at, const glm::vec3 &worldUp) {
    const glm::vec3 diff = at - eye;
    const float lenSq = glm::dot(diff, diff);
    if (lenSq < 1e-8f) {
        return {.right = {1.0f, 0.0f, 0.0f}, .up = {0.0f, 1.0f, 0.0f}};
    }
    const glm::vec3 forward = diff / std::sqrt(lenSq);
    glm::vec3 right = glm::cross(forward, worldUp);
    if (glm::dot(right, right) < 1e-6f) {
        right = glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f));
    }
    right = glm::normalize(right);
    const glm::vec3 orthoUp = glm::normalize(glm::cross(right, forward));
    return {.right = right, .up = orthoUp};
}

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
    : eye(parent.eye), at(parent.at), up(parent.up), size(parent.size), referenceSampleEye(referenceSampleEye),
      referenceSampleAt(referenceSampleAt), level(parent.level + 1) {
    weight = computeLevelWeight(level);
    configureLeafNodes();
}

QuadTreeLightSource::QuadTreeLightSource(const Light &light)
    : eye(light.eye), at(light.at), up(light.up), size(light.size), level(0), weight(0.25f) {
    configureLeafNodes();
}

void QuadTreeLightSource::buildFirstLevel() {
    level = 0;
    weight = 0.25f;
    configureLeafNodes();
    updateReferenceSamples(eye, at);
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
    const float step = static_cast<float>(size) / static_cast<float>(div);
    const int col = sampleIndex % 2;
    const int row = sampleIndex / 2;

    const TangentBasis basis = computeLightTangentBasis(eye, at, up);
    const float dx = -step + (2.0f * step * static_cast<float>(col));
    const float dy = -step + (2.0f * step * static_cast<float>(row));
    return sample + dx * basis.right + dy * basis.up;
}

glm::vec3 QuadTreeLightSource::computeReferenceSamples(glm::vec3 sample, int sampleIndex) const {
    const int div = powerOfTwo(level + 2);
    const float step = static_cast<float>(size) / static_cast<float>(div);
    const int col = sampleIndex % 2;
    const int row = sampleIndex / 2;

    const TangentBasis basis = computeLightTangentBasis(eye, at, up);
    const float dx = -step + (2.0f * step * static_cast<float>(col));
    const float dy = -step + (2.0f * step * static_cast<float>(row));
    return sample + dx * basis.right + dy * basis.up;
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
