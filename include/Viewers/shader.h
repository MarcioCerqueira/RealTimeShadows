#ifndef SHADER_H
#define SHADER_H

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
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

struct ShaderSources {
    std::string vertex;
    std::string fragment;
};

struct GLVersion {
    int major = 0;
    int minor = 0;
};

int printOglError(const char *file, int line);

#define printOpenGLError() printOglError(__FILE__, __LINE__)

[[nodiscard]] std::optional<ShaderSources> readShaderSource(std::string_view fileName);
[[nodiscard]] std::optional<GLVersion> getGlVersion();
[[nodiscard]] GLuint loadShaderProgram(std::string_view shaderName);
void deleteShaderProgram(GLuint &program);

template <typename... Programs> void deleteShaderPrograms(Programs &...programs) {
    static_assert((std::is_same_v<Programs, GLuint> && ...), "deleteShaderPrograms requires GLuint arguments");
    (deleteShaderProgram(programs), ...);
}

#endif
