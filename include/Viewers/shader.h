#ifndef SHADER_H
#define SHADER_H

#include <algorithm>
#include <compare>
#include <concepts>
#include <cstdint>
#include <expected>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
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

    auto operator<=>(const GLVersion &) const = default;
};

int printOpenGLError(std::source_location location = std::source_location::current());

[[nodiscard]] std::expected<ShaderSources, std::string> readShaderSource(std::string_view fileName);
[[nodiscard]] std::expected<GLVersion, std::string> getGlVersion();
[[nodiscard]] GLuint loadShaderProgram(std::string_view shaderName);
void deleteShaderProgram(GLuint &program);

template <std::same_as<GLuint>... Programs> void deleteShaderPrograms(Programs &...programs) {
    (deleteShaderProgram(programs), ...);
}

inline void deleteGLHandles(std::span<GLuint> handles, std::invocable<GLsizei, const GLuint *> auto deleter) {
    if (!handles.empty() && handles.front() != 0) {
        deleter(static_cast<GLsizei>(handles.size()), handles.data());
        std::ranges::fill(handles, 0u);
    }
}

#endif
