#ifndef LIGHTSOURCE_H
#define LIGHTSOURCE_H

#include "glm/glm.hpp"

class LightSource {
  public:
    LightSource() = default;
    virtual ~LightSource() = default;

    const glm::vec3 &getUp() const { return up; }
    const glm::vec3 &getEye() const { return eye; }
    const glm::vec3 &getAt() const { return at; }
    int getSize() const { return size; }

    void setEye(const glm::vec3 &eye) { this->eye = eye; }
    void setAt(const glm::vec3 &at) { this->at = at; }
    void setUp(const glm::vec3 &up) { this->up = up; }
    void setSize(int size) { this->size = size; }

  private:
    glm::vec3 eye{0.0f};
    glm::vec3 at{0.0f};
    glm::vec3 up{0.0f, 0.0f, 1.0f};
    int size = 0;
};

#endif
