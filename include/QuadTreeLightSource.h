#ifndef QUADTREELIGHTSOURCE_H
#define QUADTREELIGHTSOURCE_H

#include <array>
#include <memory>
#include <type_traits>
#include <glm/glm.hpp>

struct Light {
    glm::vec3 eye{0.0f};
    glm::vec3 at{0.0f};
    glm::vec3 up{0.0f, 0.0f, 1.0f};
    int size = 16;
};

class QuadTreeLightSource {
  public:
    QuadTreeLightSource(const QuadTreeLightSource &parent, const glm::vec3 &referenceSampleEye,
                        const glm::vec3 &referenceSampleAt);
    explicit QuadTreeLightSource(const Light &light);

    void buildFirstLevel();
    void condense();
    void configureLeafNodes();

    [[nodiscard]] const glm::vec3 &getEye() const noexcept { return eye; }
    [[nodiscard]] const glm::vec3 &getAt() const noexcept { return at; }
    [[nodiscard]] const glm::vec3 &getUp() const noexcept { return up; }
    [[nodiscard]] int getSize() const noexcept { return size; }
    void setEye(const glm::vec3 &value) noexcept { eye = value; }
    void setAt(const glm::vec3 &value) noexcept { at = value; }

    [[nodiscard]] glm::vec3 getEye(int sampleIndex) const;
    [[nodiscard]] glm::vec3 getAt(int sampleIndex) const;
    template <typename Self>
    [[nodiscard]] auto getChildNode(this Self &self, int index) noexcept
        -> std::conditional_t<std::is_const_v<Self>, const QuadTreeLightSource *, QuadTreeLightSource *> {
        return self.nodes[static_cast<size_t>(index)].get();
    }
    [[nodiscard]] int getLevel() const noexcept { return level; }
    [[nodiscard]] float getWeight() const noexcept { return weight; }
    [[nodiscard]] bool hasAnyChildren() const noexcept { return hasChildren; }
    void subdivide();
    void updateReferenceSamples(const glm::vec3 &referenceSampleEye, const glm::vec3 &referenceSampleAt);

  private:
    glm::vec3 computeUniformSamples(glm::vec3 sample, int sampleIndex) const;
    glm::vec3 computeReferenceSamples(glm::vec3 sample, int sampleIndex) const;

    glm::vec3 eye{0.0f};
    glm::vec3 at{0.0f};
    glm::vec3 up{0.0f, 0.0f, 1.0f};
    int size = 0;

    glm::vec3 referenceSampleEye{0.0f};
    glm::vec3 referenceSampleAt{0.0f};
    int level = 0;
    float weight = 0.0f;
    bool hasChildren = false;
    std::array<std::unique_ptr<QuadTreeLightSource>, 4> nodes;
};

#endif
