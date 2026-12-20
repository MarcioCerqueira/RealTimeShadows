#ifndef MYGLGEOMETRYVIEWER_H
#define MYGLGEOMETRYVIEWER_H

#include <stdio.h>
#include <stdlib.h>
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
    MyGLGeometryViewer();
    void configureAmbient(int windowWidth, int windowHeight);
    void configureGBuffer(const ShadowParams &shadowParams);
    void configureLight();
    void configureLinearization();
    void configureMoments(const ShadowParams &shadowParams);
    void configurePhong(glm::vec3 lightPosition, glm::vec3 cameraPosition);
    void configureShadow(const ShadowParams &shadowParams);
    void configureRevectorization(const ShadowParams &shadowParams, int imageWidth, int imageHeight);
    void drawPlane(float x, float y, float z);
    void drawMesh(GLuint *VBOs, int numberOfIndices, int numberOfTexCoords, int numberOfColors, bool textureFromImage,
                  GLuint *textures, int numberOfTextures);
    glm::mat4 getProjectionMatrix() { return projection; }
    glm::mat4 getViewMatrix() { return view; }
    glm::mat4 getModelMatrix() { return model; }
    glm::mat4 getPSRMatrix() { return psr; }
    float *getMVMatrix();
    void loadVBOs(GLuint *VBOs, Mesh *scene);
    void setEye(const glm::vec3 &eye) { this->eye = eye; }
    void setLook(const glm::vec3 &look) { this->look = look; }
    void setUp(const glm::vec3 &up) { this->up = up; }
    void setShaderProg(GLuint shaderProg) { this->shaderProg = shaderProg; }
    void setProjectionMatrix(const glm::mat4 &projection) { this->projection = projection; }
    void setViewMatrix(const glm::mat4 &view) { this->view = view; }
    void setModelMatrix(const glm::mat4 &model) { this->model = model; }
    void setPSRMatrix(const glm::mat4 &psr) { this->psr = psr; }
    void setIsCameraViewpoint(bool isCameraViewpoint) { this->isCameraViewpoint = isCameraViewpoint; }

    glm::mat4 projection;
    glm::mat4 view;
    glm::mat4 model;
    glm::mat4 psr;
    glm::mat3 normalMatrix;
    glm::vec3 eye;
    glm::vec3 look;
    glm::vec3 up;
    GLuint shaderProg;
    float fov;
    float zNear;
    float zFar;
    bool isCameraViewpoint;
    bool hasNormalMatrixBeenSet;
};

#endif
