#ifndef MYGLGEOMETRYVIEWER_H
#define MYGLGEOMETRYVIEWER_H

#include <array>
#include <span>
#include <GL/glew.h>
#include <GL/glut.h>
#include "Viewers/ShadowParams.h"
#include "Scene/Mesh.h"
#include "glm/glm.hpp"
#include "glm/gtc/matrix_transform.hpp"
#include "glm/gtx/transform2.hpp"
#include "glm/gtc/matrix_inverse.hpp"

class MyGLGeometryViewer {
  public:
    MyGLGeometryViewer() = default;

    void configureAmbient(int windowWidth, int windowHeight);
    void configureGBuffer(const ShadowParams &shadowParams);
    void configureLight();
    void configureLinearization();
    void configureMoments(const ShadowParams &shadowParams);
    void configurePhong(const glm::vec3 &lightPosition, const glm::vec3 &cameraPosition);
    void configureShadow(const ShadowParams &shadowParams);
    void configureRevectorization(const ShadowParams &shadowParams, int imageWidth, int imageHeight);
    void drawPlane(float x, float y, float z);
    void drawMesh(std::span<const GLuint, 5> VBOs, const Mesh &mesh, std::span<const GLuint, 4> textures);
    [[nodiscard]] const glm::mat4 &getProjectionMatrix() const { return projection; }
    [[nodiscard]] const glm::mat4 &getViewMatrix() const { return view; }
    [[nodiscard]] const glm::mat4 &getModelMatrix() const { return model; }
    [[nodiscard]] const glm::mat4 &getPSRMatrix() const { return psr; }
    [[nodiscard]] std::array<float, 16> getMVMatrix() const;
    void loadVBOs(std::span<const GLuint, 5> VBOs, const Mesh &scene);
    void setEye(const glm::vec3 &eye) { this->eye = eye; }
    void setLook(const glm::vec3 &look) { this->look = look; }
    void setUp(const glm::vec3 &up) { this->up = up; }
    void setShaderProg(GLuint shaderProg) { this->shaderProg = shaderProg; }
    void setProjectionMatrix(const glm::mat4 &projection) { this->projection = projection; }
    void setViewMatrix(const glm::mat4 &view) { this->view = view; }
    void setModelMatrix(const glm::mat4 &model) { this->model = model; }
    void setPSRMatrix(const glm::mat4 &psr) { this->psr = psr; }
    void setIsCameraViewpoint(bool isCameraViewpoint) { this->isCameraViewpoint = isCameraViewpoint; }

    glm::mat4 projection{1.0f};
    glm::mat4 view{1.0f};
    glm::mat4 model{1.0f};
    glm::mat4 psr{1.0f};
    glm::mat3 normalMatrix{1.0f};
    glm::vec3 eye{0.0f};
    glm::vec3 look{0.0f};
    glm::vec3 up{0.0f, 0.0f, 1.0f};
    GLuint shaderProg = 0;
    float fov = 45.0f;
    float zNear = 1.0f;
    float zFar = 1000.0f;
    bool isCameraViewpoint = false;
    bool hasNormalMatrixBeenSet = false;
};

#endif
