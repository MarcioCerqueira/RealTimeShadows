#ifndef SHADER_H
#define SHADER_H

#include <cstdint>
#include <string>
#include <GL/glew.h>

#if defined(__APPLE__) || defined(MACOSX)
#include <GLUT/glut.h>
#else
#include <GL/glut.h>
#endif

//
// Shader types
//
enum class ShaderType : std::uint8_t { Vertex, Fragment };

int printOglError(const char *file, int line);

#define printOpenGLError() printOglError(__FILE__, __LINE__)

bool readShaderSource(const std::string &fileName, std::string &vertexShader, std::string &fragmentShader);
void getGlVersion(int &major, int &minor);
GLuint loadShaderProgram(const std::string &shaderName);
void deleteShaderProgram(GLuint &program);

#endif
