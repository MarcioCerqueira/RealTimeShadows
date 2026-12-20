#ifndef MYGLTEXTUREVIEWER_H
#define MYGLTEXTUREVIEWER_H

#include <array>
#include <vector>
#include <GL/glew.h>
#include <GL/glut.h>

class MyGLTextureViewer {
  public:
    void createDepthComponentTextureArray(GLuint texture, int imageWidth, int imageHeight, int size);
    void createRGBATextureArray(GLuint texture, int imageWidth, int imageHeight, int size);
    void loadDepthComponentTexture(const float *data, GLuint texture, int imageWidth, int imageHeight);
    void loadRGTexture(const float *data, GLuint texture, int imageWidth, int imageHeight,
                       GLint param = GL_LINEAR_MIPMAP_LINEAR);
    void loadRGBTexture(const unsigned char *data, GLuint texture, int imageWidth, int imageHeight);
    void loadRGBTexture(const float *data, GLuint texture, int imageWidth, int imageHeight,
                        GLint param = GL_LINEAR_MIPMAP_LINEAR);
    void loadRGBATexture(const float *data, GLuint texture, int imageWidth, int imageHeight,
                         GLint param = GL_LINEAR_MIPMAP_LINEAR);
    void loadRGBATexture(const int *data, GLuint texture, int imageWidth, int imageHeight,
                         GLint param = GL_LINEAR_MIPMAP_LINEAR);
    void loadFrameBufferTexture(int x, int y, int width, int height, unsigned char *frameBuffer);
    void loadQuad();
    void cleanup();
    void configureSeparableFilter(const std::vector<float> &kernel, bool horizontal, bool vertical,
                                  float sigmaSpace = 0.0f, float sigmaColor = 0.0f);
    void configureSeparableFilter(int order, bool horizontal, bool vertical, float shadowIntensity = 0.0f);
    void drawTextureQuad();
    void drawTextureOnShader(GLuint texture, int imageWidth, int imageHeight, bool generateMipmap = false);
    void drawTexturesForBilateralFiltering(GLuint lightDepthTexture, GLuint eyeDepthTexture, GLuint shadowTexture,
                                           int imageWidth, int imageHeight);
    void drawShadow(GLuint sceneColorTexture, GLuint shadowTexture, int windowWidth, int windowHeight,
                    GLuint shaderProg);
    void sendData(GLuint shaderProg) const {
        const GLint texLoc = glGetUniformLocation(shaderProg, "model");
        glUniformMatrix4fv(texLoc, 1, GL_FALSE, lightModelView.data());
    }
    void setShaderProg(GLuint shaderProg) { this->shaderProg = shaderProg; }

  private:
    std::array<GLfloat, 16> lightModelView = {};
    GLuint shaderProg = 0;
    GLuint vbo_cube_texcoords = 0;
    GLuint ibo_cube_elements = 0;
};

#endif
