#include "Viewers/shader.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {

void printShaderInfoLog(GLuint shader) {
    GLint infologLength = 0;
    GLsizei charsWritten = 0;

    printOpenGLError();
    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &infologLength);
    printOpenGLError();

    if (infologLength > 0) {
        std::string infoLog(static_cast<size_t>(infologLength), '\0');
        glGetShaderInfoLog(shader, infologLength, &charsWritten, &infoLog[0]);
        std::cout << "Shader InfoLog:\n" << infoLog.c_str() << "\n\n";
    }
    printOpenGLError();
}

void printProgramInfoLog(GLuint program) {
    GLint infologLength = 0;
    GLsizei charsWritten = 0;

    printOpenGLError();
    glGetProgramiv(program, GL_INFO_LOG_LENGTH, &infologLength);
    printOpenGLError();

    if (infologLength > 0) {
        std::string infoLog(static_cast<size_t>(infologLength), '\0');
        glGetProgramInfoLog(program, infologLength, &charsWritten, &infoLog[0]);
        std::cout << "Program InfoLog:\n" << infoLog.c_str() << "\n\n";
    }
    printOpenGLError();
}

std::string resolveShaderPath(const std::string &fileName, ShaderType shaderType) {
    std::string ext;
    switch (shaderType) {
    case ShaderType::Vertex:
        ext = ".vert";
        break;
    case ShaderType::Fragment:
        ext = ".frag";
        break;
    }

    std::string localCandidate = fileName + ext;
    {
        std::ifstream probe(localCandidate);
        if (probe.is_open()) {
            return localCandidate;
        }
    }

#ifdef RTS_SHADER_BASE_DIR
    std::string baseCandidate = std::string(RTS_SHADER_BASE_DIR) + "/" + fileName + ext;
    {
        std::ifstream probe(baseCandidate);
        if (probe.is_open()) {
            return baseCandidate;
        }
    }
#endif

    return localCandidate;
}

bool readShaderFile(const std::string &fileName, ShaderType shaderType, std::string &outSource) {
    const std::string path = resolveShaderPath(fileName, shaderType);
    std::ifstream file(path);
    if (!file.is_open()) {
        return false;
    }

    std::ostringstream buffer;
    buffer << file.rdbuf();
    if (file.bad()) {
        return false;
    }

    outSource = buffer.str();
    return !outSource.empty();
}

GLuint compileAndLinkProgram(const std::string &shVertex, const std::string &shFragment) {
    GLint vertCompiled = 0;
    GLint fragCompiled = 0;
    GLint linked = 0;

    const GLuint vertexShader = glCreateShader(GL_VERTEX_SHADER);
    const GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);

    const GLchar *vertPtr = shVertex.c_str();
    const GLchar *fragPtr = shFragment.c_str();
    glShaderSource(vertexShader, 1, &vertPtr, nullptr);
    glShaderSource(fragmentShader, 1, &fragPtr, nullptr);

    glCompileShader(vertexShader);
    printOpenGLError();
    glGetShaderiv(vertexShader, GL_COMPILE_STATUS, &vertCompiled);
    printShaderInfoLog(vertexShader);

    glCompileShader(fragmentShader);
    printOpenGLError();
    glGetShaderiv(fragmentShader, GL_COMPILE_STATUS, &fragCompiled);
    printShaderInfoLog(fragmentShader);

    if (vertCompiled == 0 || fragCompiled == 0) {
        glDeleteShader(vertexShader);
        glDeleteShader(fragmentShader);
        return 0;
    }

    const GLuint program = glCreateProgram();
    glAttachShader(program, vertexShader);
    glAttachShader(program, fragmentShader);

    glLinkProgram(program);
    printOpenGLError();
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    printProgramInfoLog(program);

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);

    if (linked == 0) {
        glDeleteProgram(program);
        return 0;
    }

    return program;
}

} // namespace

bool readShaderSource(const std::string &fileName, std::string &vertexShader, std::string &fragmentShader) {
    if (!readShaderFile(fileName, ShaderType::Vertex, vertexShader)) {
        std::cerr << "ERROR: Cannot read shader file " << fileName << ".vert\n";
        vertexShader.clear();
        fragmentShader.clear();
        return false;
    }
    if (!readShaderFile(fileName, ShaderType::Fragment, fragmentShader)) {
        std::cerr << "ERROR: Cannot read shader file " << fileName << ".frag\n";
        vertexShader.clear();
        fragmentShader.clear();
        return false;
    }

    return true;
}

int printOglError(const char *file, int line) {
    GLenum glErr = glGetError();
    int retCode = 0;

    while (glErr != GL_NO_ERROR) {
        std::cout << "glError in file " << file << " @ line " << line << ": " << gluErrorString(glErr) << '\n';
        retCode = 1;
        glErr = glGetError();
    }
    return retCode;
}

void getGlVersion(int &major, int &minor) {
    const auto *verstr = reinterpret_cast<const char *>(glGetString(GL_VERSION));
    if (verstr == nullptr) {
        major = 0;
        minor = 0;
        std::cerr << "Invalid GL_VERSION format!!!\n";
        return;
    }

    std::istringstream iss(verstr);
    char dot = '\0';
    if (!(iss >> major >> dot >> minor) || dot != '.') {
        major = 0;
        minor = 0;
        std::cerr << "Invalid GL_VERSION format!!!\n";
    }
}

GLuint loadShaderProgram(const std::string &shaderName) {
    static bool versionChecked = false;
    if (!versionChecked) {
        int glMajor = 0;
        int glMinor = 0;
        getGlVersion(glMajor, glMinor);
        std::cout << "GL_VERSION major=" << glMajor << " minor=" << glMinor << '\n';
        if (glMajor < 2) {
            throw std::runtime_error("Support for OpenGL 2.0 is required for this demo.");
        }
        versionChecked = true;
    }

    std::string vertexShaderSource;
    std::string fragmentShaderSource;
    if (!readShaderSource(shaderName, vertexShaderSource, fragmentShaderSource)) {
        throw std::runtime_error("Failed to read shader: " + shaderName);
    }

    const GLuint program = compileAndLinkProgram(vertexShaderSource, fragmentShaderSource);
    if (program == 0) {
        throw std::runtime_error("Failed to compile/link shader: " + shaderName);
    }

    glUseProgram(0);
    return program;
}
