#include "Viewers/shader.h"

#include <charconv>
#include <concepts>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace {

template <std::invocable<GLuint, GLenum, GLint *> GetIvFn,
          std::invocable<GLuint, GLsizei, GLsizei *, GLchar *> GetLogFn>
void printInfoLog(GLuint handle, std::string_view label, GetIvFn getIv, GetLogFn getLog) {
    GLint infologLength = 0;
    GLsizei charsWritten = 0;

    printOpenGLError();
    getIv(handle, GL_INFO_LOG_LENGTH, &infologLength);
    printOpenGLError();

    if (infologLength > 0) {
        std::string infoLog(static_cast<size_t>(infologLength), '\0');
        getLog(handle, infologLength, &charsWritten, infoLog.data());
        std::cout << label << " InfoLog:\n" << infoLog.c_str() << "\n\n";
    }
    printOpenGLError();
}

constexpr std::string_view shaderExtension(ShaderType shaderType) noexcept {
    using enum ShaderType;
    switch (shaderType) {
    case Vertex:
        return ".vert";
    case Fragment:
        return ".frag";
    }
    return "";
}

std::filesystem::path resolveShaderPath(std::string_view fileName, ShaderType shaderType) {
    std::string localName(fileName);
    localName += shaderExtension(shaderType);
    std::filesystem::path localCandidate(localName);

    std::error_code ec;
    if (std::filesystem::is_regular_file(localCandidate, ec) && !ec) {
        return localCandidate;
    }

#ifdef RTS_SHADER_BASE_DIR
    std::filesystem::path baseCandidate = std::filesystem::path(RTS_SHADER_BASE_DIR) / localCandidate;
    ec.clear();
    if (std::filesystem::is_regular_file(baseCandidate, ec) && !ec) {
        return baseCandidate;
    }
#endif

    return localCandidate;
}

std::optional<std::string> readShaderFile(std::string_view fileName, ShaderType shaderType) {
    const std::filesystem::path path = resolveShaderPath(fileName, shaderType);
    if (std::ifstream file(path); file.is_open()) {
        std::ostringstream buffer;
        buffer << file.rdbuf();
        if (file.bad()) {
            return std::nullopt;
        }
        std::string source = buffer.str();
        if (source.empty()) {
            return std::nullopt;
        }
        return source;
    }
    return std::nullopt;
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
    printInfoLog(vertexShader, "Shader", glGetShaderiv, glGetShaderInfoLog);

    glCompileShader(fragmentShader);
    printOpenGLError();
    glGetShaderiv(fragmentShader, GL_COMPILE_STATUS, &fragCompiled);
    printInfoLog(fragmentShader, "Shader", glGetShaderiv, glGetShaderInfoLog);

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
    printInfoLog(program, "Program", glGetProgramiv, glGetProgramInfoLog);

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);

    if (linked == 0) {
        glDeleteProgram(program);
        return 0;
    }

    return program;
}

} // namespace

std::optional<ShaderSources> readShaderSource(std::string_view fileName) {
    auto vertex = readShaderFile(fileName, ShaderType::Vertex);
    if (!vertex) {
        std::cerr << "ERROR: Cannot read shader file " << fileName << ".vert\n";
        return std::nullopt;
    }
    auto fragment = readShaderFile(fileName, ShaderType::Fragment);
    if (!fragment) {
        std::cerr << "ERROR: Cannot read shader file " << fileName << ".frag\n";
        return std::nullopt;
    }

    return ShaderSources{.vertex = std::move(*vertex), .fragment = std::move(*fragment)};
}

int printOpenGLError(std::source_location location) {
    GLenum glErr = glGetError();
    int retCode = 0;

    while (glErr != GL_NO_ERROR) {
        const GLubyte *errStr = gluErrorString(glErr);
        std::cout << std::format("glError in file {} @ line {}: {}\n", location.file_name(), location.line(),
                                 errStr != nullptr ? reinterpret_cast<const char *>(errStr) : "unknown error");
        retCode = 1;
        glErr = glGetError();
    }
    return retCode;
}

std::optional<GLVersion> getGlVersion() {
    const auto *verstr = reinterpret_cast<const char *>(glGetString(GL_VERSION));
    if (verstr == nullptr) {
        std::cerr << "Invalid GL_VERSION format!!!\n";
        return std::nullopt;
    }

    const std::string_view versionView(verstr);
    const char *const end = versionView.data() + versionView.size();
    GLVersion version;

    const auto [majorEnd, majorEc] =
        std::from_chars(versionView.data(), end, version.major); // NOLINT(bugprone-suspicious-stringview-data-usage)
    if (majorEc != std::errc{} || majorEnd == end || *majorEnd != '.') {
        std::cerr << "Invalid GL_VERSION format!!!\n";
        return std::nullopt;
    }

    if (const auto [minorEnd, minorEc] = std::from_chars(majorEnd + 1, end, version.minor); minorEc != std::errc{}) {
        std::cerr << "Invalid GL_VERSION format!!!\n";
        return std::nullopt;
    }

    return version;
}

GLuint loadShaderProgram(std::string_view shaderName) {
    static bool versionChecked = false;
    if (!versionChecked) {
        if (const auto version = getGlVersion(); version) {
            const auto [glMajor, glMinor] = *version;
            std::cout << std::format("GL_VERSION major={} minor={}\n", glMajor, glMinor);
            if (*version < GLVersion{.major = 2, .minor = 0}) {
                throw std::runtime_error("Support for OpenGL 2.0 is required for this demo.");
            }
        } else {
            throw std::runtime_error("Support for OpenGL 2.0 is required for this demo.");
        }
        versionChecked = true;
    }

    const auto sources = readShaderSource(shaderName);
    if (!sources) {
        throw std::runtime_error(std::format("Failed to read shader: {}", shaderName));
    }

    const auto &[vertexShaderSource, fragmentShaderSource] = *sources;
    const GLuint program = compileAndLinkProgram(vertexShaderSource, fragmentShaderSource);
    if (program == 0) {
        throw std::runtime_error(std::format("Failed to compile/link shader: {}", shaderName));
    }

    glUseProgram(0);
    return program;
}

void deleteShaderProgram(GLuint &program) {
    if (program != 0) {
        glDeleteProgram(std::exchange(program, 0u));
    }
}
