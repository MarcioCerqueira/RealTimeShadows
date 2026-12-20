#include "Viewers/MyGLTextureViewer.h"

#include <initializer_list>
#include <type_traits>
#include <utility>

void MyGLTextureViewer::createDepthComponentTextureArray(GLuint texture, int imageWidth, int imageHeight, int size) {
    glBindTexture(GL_TEXTURE_2D_ARRAY, texture);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);

    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_DEPTH_COMPONENT32F_NV, imageWidth, imageHeight, size);
}

void MyGLTextureViewer::createRGBATextureArray(GLuint texture, int imageWidth, int imageHeight, int size) {
    glBindTexture(GL_TEXTURE_2D_ARRAY, texture);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);

    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, imageWidth, imageHeight, size);
}

void MyGLTextureViewer::loadDepthComponentTexture(const float *data, GLuint texture, int imageWidth, int imageHeight) {
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F_NV, imageWidth, imageHeight, 0, GL_DEPTH_COMPONENT, GL_FLOAT,
                 data);
}

void MyGLTextureViewer::loadRGTexture(const float *data, GLuint texture, int imageWidth, int imageHeight, GLint param) {
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, param);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, param);
    glTexParameteri(GL_TEXTURE_2D, GL_GENERATE_MIPMAP, GL_TRUE);
    glTexEnvf(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RG32F, imageWidth, imageHeight, 0, GL_RG, GL_FLOAT, data);
    glGenerateMipmap(GL_TEXTURE_2D);
}

void MyGLTextureViewer::loadRGBTexture(const unsigned char *data, GLuint texture, int imageWidth, int imageHeight) {
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexEnvf(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, imageWidth, imageHeight, 0, GL_RGB, GL_UNSIGNED_BYTE, data);
}

void MyGLTextureViewer::loadRGBTexture(const float *data, GLuint texture, int imageWidth, int imageHeight,
                                       GLint param) {
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, param);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, param);
    glTexParameteri(GL_TEXTURE_2D, GL_GENERATE_MIPMAP, GL_TRUE);
    glTexEnvf(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB32F, imageWidth, imageHeight, 0, GL_RGB, GL_FLOAT, data);
    glGenerateMipmap(GL_TEXTURE_2D);
}

void MyGLTextureViewer::loadRGBATexture(const float *data, GLuint texture, int imageWidth, int imageHeight,
                                        GLint param) {
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, param);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, param);
    glTexParameteri(GL_TEXTURE_2D, GL_GENERATE_MIPMAP, GL_TRUE);
    glTexEnvf(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, imageWidth, imageHeight, 0, GL_RGBA, GL_FLOAT, data);
    glGenerateMipmap(GL_TEXTURE_2D);
}

void MyGLTextureViewer::loadRGBATexture(const int *data, GLuint texture, int imageWidth, int imageHeight, GLint param) {
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, param);
    glTexParameteri(GL_TEXTURE_2D, GL_GENERATE_MIPMAP, GL_TRUE);
    glTexEnvf(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32I_EXT, imageWidth, imageHeight, 0, GL_RGBA_INTEGER_EXT, GL_INT, data);
    glGenerateMipmap(GL_TEXTURE_2D);
}

void MyGLTextureViewer::loadFrameBufferTexture(int x, int y, int width, int height, unsigned char *frameBuffer) {
    glReadPixels(x, y, width, height, GL_RGB, GL_UNSIGNED_BYTE, frameBuffer);
}

void MyGLTextureViewer::loadQuad() {
    auto createStaticBuffer = [](GLuint &buffer, GLenum target, const auto &data) {
        using ElementType = typename std::decay_t<decltype(data)>::value_type;
        glGenBuffers(1, &buffer);
        glBindBuffer(target, buffer);
        glBufferData(target, static_cast<GLsizeiptr>(data.size() * sizeof(ElementType)), data.data(), GL_STATIC_DRAW);
    };

    const std::array<GLfloat, 8> cubeTexcoords = {{-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f}};
    createStaticBuffer(vbo_cube_texcoords, GL_ARRAY_BUFFER, cubeTexcoords);

    const std::array<GLuint, 6> cubeElements = {{3, 1, 0, 2, 3, 0}};
    createStaticBuffer(ibo_cube_elements, GL_ELEMENT_ARRAY_BUFFER, cubeElements);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
}

void MyGLTextureViewer::cleanup() {
    for (GLuint *buffer : {&vbo_cube_texcoords, &ibo_cube_elements}) {
        if (*buffer != 0) {
            const GLuint released = std::exchange(*buffer, 0u);
            glDeleteBuffers(1, &released);
        }
    }
}

void MyGLTextureViewer::configureSeparableFilter(const std::vector<float> &kernel, bool horizontal, bool vertical,
                                                 float sigmaSpace, float sigmaColor) {
    glUseProgram(shaderProg);

    const GLint order = static_cast<GLint>(kernel.size());
    const GLint orderID = glGetUniformLocation(shaderProg, "order");
    glUniform1i(orderID, order);

    const GLint horizontalID = glGetUniformLocation(shaderProg, "horizontal");
    glUniform1i(horizontalID, horizontal ? 1 : 0);

    const GLint verticalID = glGetUniformLocation(shaderProg, "vertical");
    glUniform1i(verticalID, vertical ? 1 : 0);

    const GLint filterID = glGetUniformLocation(shaderProg, "kernel");
    glUniform1fv(filterID, static_cast<GLsizei>(kernel.size()), kernel.data());

    const GLint sigmaSpaceID = glGetUniformLocation(shaderProg, "sigmaSpace");
    glUniform1f(sigmaSpaceID, sigmaSpace);

    const GLint sigmaColorID = glGetUniformLocation(shaderProg, "sigmaColor");
    glUniform1f(sigmaColorID, sigmaColor);
}

void MyGLTextureViewer::configureSeparableFilter(int order, bool horizontal, bool vertical, float shadowIntensity) {
    glUseProgram(shaderProg);

    const GLint orderID = glGetUniformLocation(shaderProg, "order");
    glUniform1i(orderID, order);

    const GLint horizontalID = glGetUniformLocation(shaderProg, "horizontal");
    glUniform1i(horizontalID, horizontal ? 1 : 0);

    const GLint verticalID = glGetUniformLocation(shaderProg, "vertical");
    glUniform1i(verticalID, vertical ? 1 : 0);

    const GLint shadowIntensityID = glGetUniformLocation(shaderProg, "shadowIntensity");
    glUniform1f(shadowIntensityID, shadowIntensity);

    const GLint separableFilterID = glGetUniformLocation(shaderProg, "separableFilter");
    glUniform1i(separableFilterID, (horizontal && vertical) ? 0 : 1);
}

void MyGLTextureViewer::drawTextureQuad() {
    const GLint attributeTexcoord = glGetAttribLocation(shaderProg, "texcoord");
    glEnableVertexAttribArray(attributeTexcoord);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_cube_texcoords);
    glVertexAttribPointer(attributeTexcoord, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_cube_elements);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, nullptr);

    glDisableVertexAttribArray(attributeTexcoord);
}

void MyGLTextureViewer::drawTextureOnShader(GLuint texture, int imageWidth, int imageHeight, bool generateMipmap) {
    glUseProgram(shaderProg);

    const GLint width = glGetUniformLocation(shaderProg, "width");
    glUniform1i(width, imageWidth);
    const GLint height = glGetUniformLocation(shaderProg, "height");
    glUniform1i(height, imageHeight);

    const GLint shadowMap = glGetUniformLocation(shaderProg, "image");
    glUniform1i(shadowMap, 7);

    glActiveTexture(GL_TEXTURE7);
    glBindTexture(GL_TEXTURE_2D, texture);
    if (generateMipmap) {
        glGenerateMipmap(GL_TEXTURE_2D);
    }

    drawTextureQuad();

    glActiveTexture(GL_TEXTURE7);
    glDisable(GL_TEXTURE_2D);

    glUseProgram(0);
}

void MyGLTextureViewer::drawTexturesForBilateralFiltering(GLuint lightDepthTexture, GLuint eyeDepthTexture,
                                                          GLuint shadowTexture, int imageWidth, int imageHeight) {
    glUseProgram(shaderProg);

    const GLint width = glGetUniformLocation(shaderProg, "width");
    glUniform1i(width, imageWidth);
    const GLint height = glGetUniformLocation(shaderProg, "height");
    glUniform1i(height, imageHeight);

    const GLint lightDepthTextureID = glGetUniformLocation(shaderProg, "lightDepthTexture");
    glUniform1i(lightDepthTextureID, 7);

    glActiveTexture(GL_TEXTURE7);
    glBindTexture(GL_TEXTURE_2D, lightDepthTexture);
    glGenerateMipmap(GL_TEXTURE_2D);

    const GLint eyeDepthTextureID = glGetUniformLocation(shaderProg, "eyeDepthTexture");
    glUniform1i(eyeDepthTextureID, 8);

    glActiveTexture(GL_TEXTURE8);
    glBindTexture(GL_TEXTURE_2D, eyeDepthTexture);
    glGenerateMipmap(GL_TEXTURE_2D);

    const GLint shadowTextureID = glGetUniformLocation(shaderProg, "shadowTexture");
    glUniform1i(shadowTextureID, 9);

    glActiveTexture(GL_TEXTURE9);
    glBindTexture(GL_TEXTURE_2D, shadowTexture);
    glGenerateMipmap(GL_TEXTURE_2D);

    glActiveTexture(GL_TEXTURE7);
    glDisable(GL_TEXTURE_2D);

    glActiveTexture(GL_TEXTURE8);
    glDisable(GL_TEXTURE_2D);

    glActiveTexture(GL_TEXTURE9);
    glDisable(GL_TEXTURE_2D);
}

void MyGLTextureViewer::drawShadow(GLuint sceneColorTexture, GLuint shadowTexture, int windowWidth, int windowHeight,
                                   GLuint shaderProg) {
    glUseProgram(shaderProg);

    gluOrtho2D(0, windowWidth, windowHeight, 0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    GLint texLoc = glGetUniformLocation(shaderProg, "sceneMap");
    glUniform1i(texLoc, 0);
    texLoc = glGetUniformLocation(shaderProg, "shadowMap");
    glUniform1i(texLoc, 1);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, sceneColorTexture);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, shadowTexture);

    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f);
    glVertex2f(0.0f, 0.0f);
    glTexCoord2f(1.0f, 0.0f);
    glVertex2f(static_cast<GLfloat>(windowWidth), 0.0f);
    glTexCoord2f(1.0f, 1.0f);
    glVertex2f(static_cast<GLfloat>(windowWidth), static_cast<GLfloat>(windowHeight));
    glTexCoord2f(0.0f, 1.0f);
    glVertex2f(0.0f, static_cast<GLfloat>(windowHeight));
    glEnd();

    glActiveTexture(GL_TEXTURE0);
    glDisable(GL_TEXTURE_2D);
    glActiveTexture(GL_TEXTURE1);
    glDisable(GL_TEXTURE_2D);

    glUseProgram(0);
}
