#ifndef QUADTREELIGHTSOURCE_H
#define QUADTREELIGHTSOURCE_H

#include <array>
#include <memory>
#include <type_traits>
#include "glm/glm.hpp"
#include "Scene/LightSource/LightSource.h"

class QuadTreeLightSource : public LightSource {
  public:
    QuadTreeLightSource(const QuadTreeLightSource &parent, const glm::vec3 &referenceSampleEye,
                        const glm::vec3 &referenceSampleAt);
    explicit QuadTreeLightSource(const LightSource &lightSource);

    using LightSource::getAt;
    using LightSource::getEye;

    void buildFirstLevel();
    void condense();
    void configureLeafNodes();
    [[nodiscard]] glm::vec3 getEye(int sampleIndex) const;
    [[nodiscard]] glm::vec3 getAt(int sampleIndex) const;
    template <typename Self>
    [[nodiscard]] auto getChildNode(this Self &self, int index) noexcept
        -> std::conditional_t<std::is_const_v<Self>, const QuadTreeLightSource *, QuadTreeLightSource *> {
        return self.nodes[static_cast<size_t>(index)].get();
    }
    [[nodiscard]] int getLevel() const { return level; }
    [[nodiscard]] float getWeight() const { return weight; }
    [[nodiscard]] bool hasAnyChildren() const { return hasChildren; }
    void subdivide();
    void updateReferenceSamples(const glm::vec3 &referenceSampleEye, const glm::vec3 &referenceSampleAt);

  private:
    glm::vec3 computeUniformSamples(glm::vec3 sample, int sampleIndex) const;
    glm::vec3 computeReferenceSamples(glm::vec3 sample, int sampleIndex) const;

    glm::vec3 referenceSampleEye{0.0f};
    glm::vec3 referenceSampleAt{0.0f};
    int level = 0;
    float weight = 0.0f;
    bool hasChildren = false;
    std::array<std::unique_ptr<QuadTreeLightSource>, 4> nodes;
};

#endif
