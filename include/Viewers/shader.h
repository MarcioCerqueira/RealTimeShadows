#ifndef SHADER_H
#define SHADER_H

#include <cstdint>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif
#include <GL/glew.h>

#if defined(__APPLE__) || defined(MACOSX)
#include <GLUT/glut.h>
#else
#include <GL/glut.h>
#endif

//
// Shader types
//
enum EShaderType : std::uint8_t { EVertexShader, EFragmentShader };

int printOglError(const char *file, int line);

#define printOpenGLError() printOglError(__FILE__, __LINE__)

int readShaderSource(const char *fileName, GLchar **vertexShader, GLchar **fragmentShader);
void getGlVersion(int *major, int *minor);
GLuint loadShaderProgram(const char *shaderName);

#endif
