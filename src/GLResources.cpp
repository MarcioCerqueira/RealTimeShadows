#include "GLResources.h"

#include <algorithm>
#include <array>
#include <bit>
#include <compare>
#include <concepts>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <print>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>
#include "Mesh.h"

namespace {

constexpr std::string_view kFullscreenVertPath = "Shaders/Common/FullscreenQuad.vert";
constexpr std::string_view kShadowMapVertPath = "Shaders/Common/ShadowMap.vert";

struct GLVersion {
    int major = 0;
    int minor = 0;

    auto operator<=>(const GLVersion &) const = default;
};

const char *glErrorToString(GLenum error) noexcept {
    switch (error) {
    case GL_NO_ERROR:
        return "GL_NO_ERROR";
    case GL_INVALID_ENUM:
        return "GL_INVALID_ENUM";
    case GL_INVALID_VALUE:
        return "GL_INVALID_VALUE";
    case GL_INVALID_OPERATION:
        return "GL_INVALID_OPERATION";
    case GL_INVALID_FRAMEBUFFER_OPERATION:
        return "GL_INVALID_FRAMEBUFFER_OPERATION";
    case GL_OUT_OF_MEMORY:
        return "GL_OUT_OF_MEMORY";
    case GL_STACK_UNDERFLOW:
        return "GL_STACK_UNDERFLOW";
    case GL_STACK_OVERFLOW:
        return "GL_STACK_OVERFLOW";
    default:
        return "unknown OpenGL error";
    }
}

int computeMipLevels(int width, int height) noexcept {
    const int maxDim = std::max({width, height, 1});
    return static_cast<int>(std::bit_width(static_cast<unsigned int>(maxDim)));
}

bool isMipmapFilter(GLint filter) noexcept {
    return filter == GL_LINEAR_MIPMAP_LINEAR || filter == GL_NEAREST_MIPMAP_NEAREST ||
           filter == GL_LINEAR_MIPMAP_NEAREST || filter == GL_NEAREST_MIPMAP_LINEAR;
}

GLint magFilterForMinFilter(GLint filter) noexcept {
    if (filter == GL_NEAREST || filter == GL_NEAREST_MIPMAP_NEAREST || filter == GL_NEAREST_MIPMAP_LINEAR) {
        return GL_NEAREST;
    }
    return GL_LINEAR;
}

template <std::invocable<GLuint, GLenum, GLint *> GetIvFn,
          std::invocable<GLuint, GLsizei, GLsizei *, GLchar *> GetLogFn>
void printInfoLog(GLuint handle, std::string_view label, GetIvFn getIv, GetLogFn getLog) {
    GLint infologLength = 0;
    GLsizei charsWritten = 0;

    getIv(handle, GL_INFO_LOG_LENGTH, &infologLength);
    if (infologLength > 1) {
        std::string infoLog(static_cast<size_t>(infologLength), '\0');
        getLog(handle, infologLength, &charsWritten, infoLog.data());
        std::println("{} InfoLog:\n{}\n", label, infoLog.c_str());
    }
}

std::filesystem::path resolveShaderPath(std::string_view relativePath) {
    std::filesystem::path localCandidate(relativePath);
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

std::expected<std::string, std::string> readShaderFile(std::string_view filePath) {
    const std::filesystem::path path = resolveShaderPath(filePath);
    std::ifstream file(path);
    if (!file.is_open()) {
        return std::unexpected(std::format("Cannot read shader file {}", filePath));
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    if (file.bad()) {
        return std::unexpected(std::format("Error while reading shader file {}", filePath));
    }
    std::string source = buffer.str();
    if (source.empty()) {
        return std::unexpected(std::format("Shader file {} is empty", filePath));
    }
    return source;
}

void ensureOpenGL45() {
    static bool versionChecked = false;
    if (versionChecked) {
        return;
    }
    GLVersion version{};
    glGetIntegerv(GL_MAJOR_VERSION, &version.major);
    glGetIntegerv(GL_MINOR_VERSION, &version.minor);
    std::println("GL_VERSION major={} minor={}", version.major, version.minor);
    if (version < GLVersion{.major = 4, .minor = 5}) {
        throw std::runtime_error("Support for OpenGL 4.5 Core Profile is required for RealTimeShadows.");
    }
    versionChecked = true;
}

GLuint compileStage(GLenum shaderType, const std::string &source, std::string_view label) {
    const GLuint shader = glCreateShader(shaderType);
    const GLchar *srcPtr = source.c_str();
    glShaderSource(shader, 1, &srcPtr, nullptr);
    glCompileShader(shader);

    GLint compiled = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (compiled == 0) {
        std::println(stderr, "ERROR: Failed to compile shader {}", label);
        printInfoLog(shader, label, glGetShaderiv, glGetShaderInfoLog);
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

GLuint linkProgram(std::span<const GLuint> shaders, std::string_view label) {
    const GLuint program = glCreateProgram();
    for (GLuint shader : shaders) {
        glAttachShader(program, shader);
    }
    glLinkProgram(program);

    GLint linked = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (linked == 0) {
        std::println(stderr, "ERROR: Failed to link program {}", label);
        printInfoLog(program, label, glGetProgramiv, glGetProgramInfoLog);
    }

    for (GLuint shader : shaders) {
        glDetachShader(program, shader);
        glDeleteShader(shader);
    }

    if (linked == 0) {
        glDeleteProgram(program);
        return 0;
    }
    return program;
}

struct TransparentStringHash {
    using is_transparent = void;

    [[nodiscard]] size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }
    [[nodiscard]] size_t operator()(const std::string &s) const noexcept { return std::hash<std::string_view>{}(s); }
    [[nodiscard]] size_t operator()(const char *s) const noexcept { return std::hash<std::string_view>{}(s); }
};

} // namespace

struct ShaderProgram::UniformCache {
    std::unordered_map<std::string, GLint, TransparentStringHash, std::equal_to<>> locations;
};

int printOpenGLError(std::source_location location) {
    GLenum glErr = glGetError();
    int retCode = 0;

    while (glErr != GL_NO_ERROR) {
        std::println(stderr, "glError in file {} @ line {}: {} (0x{:x})", location.file_name(), location.line(),
                     glErrorToString(glErr), glErr);
        retCode = 1;
        glErr = glGetError();
    }
    return retCode;
}

// ---------------------------------------------------------------------------
// ShaderProgram
// ---------------------------------------------------------------------------

ShaderProgram::ShaderProgram() = default;

ShaderProgram::ShaderProgram(GLuint program) noexcept : program(program) {}

ShaderProgram::~ShaderProgram() {
    reset();
}

ShaderProgram::ShaderProgram(ShaderProgram &&other) noexcept
    : program(std::exchange(other.program, 0u)), uniformCache(std::move(other.uniformCache)) {}

ShaderProgram &ShaderProgram::operator=(ShaderProgram &&other) noexcept {
    if (this != &other) {
        reset();
        program = std::exchange(other.program, 0u);
        uniformCache = std::move(other.uniformCache);
    }
    return *this;
}

ShaderProgram ShaderProgram::load(std::string_view vertPath, std::string_view fragPath) {
    ensureOpenGL45();

    const auto vertSrc = readShaderFile(vertPath);
    if (!vertSrc) {
        std::println(stderr, "ERROR: {}", vertSrc.error());
        throw std::runtime_error(std::format("Failed to read vertex shader: {}", vertPath));
    }

    const auto fragSrc = readShaderFile(fragPath);
    if (!fragSrc) {
        std::println(stderr, "ERROR: {}", fragSrc.error());
        throw std::runtime_error(std::format("Failed to read fragment shader: {}", fragPath));
    }

    const GLuint vs = compileStage(GL_VERTEX_SHADER, *vertSrc, vertPath);
    if (vs == 0) {
        throw std::runtime_error(std::format("Failed to compile vertex shader: {}", vertPath));
    }

    const GLuint fs = compileStage(GL_FRAGMENT_SHADER, *fragSrc, fragPath);
    if (fs == 0) {
        glDeleteShader(vs);
        throw std::runtime_error(std::format("Failed to compile fragment shader: {}", fragPath));
    }

    const std::array stages{vs, fs};
    const GLuint handle = linkProgram(stages, std::format("{} + {}", vertPath, fragPath));
    if (handle == 0) {
        throw std::runtime_error(std::format("Failed to link shader: {} + {}", vertPath, fragPath));
    }

    return ShaderProgram(handle);
}

ShaderProgram ShaderProgram::load(std::string_view vertPath, std::string_view geomPath, std::string_view fragPath) {
    ensureOpenGL45();

    const auto vertSrc = readShaderFile(vertPath);
    if (!vertSrc) {
        std::println(stderr, "ERROR: {}", vertSrc.error());
        throw std::runtime_error(std::format("Failed to read vertex shader: {}", vertPath));
    }

    const auto geomSrc = readShaderFile(geomPath);
    if (!geomSrc) {
        std::println(stderr, "ERROR: {}", geomSrc.error());
        throw std::runtime_error(std::format("Failed to read geometry shader: {}", geomPath));
    }

    const auto fragSrc = readShaderFile(fragPath);
    if (!fragSrc) {
        std::println(stderr, "ERROR: {}", fragSrc.error());
        throw std::runtime_error(std::format("Failed to read fragment shader: {}", fragPath));
    }

    const GLuint vs = compileStage(GL_VERTEX_SHADER, *vertSrc, vertPath);
    if (vs == 0) {
        throw std::runtime_error(std::format("Failed to compile vertex shader: {}", vertPath));
    }

    const GLuint gs = compileStage(GL_GEOMETRY_SHADER, *geomSrc, geomPath);
    if (gs == 0) {
        glDeleteShader(vs);
        throw std::runtime_error(std::format("Failed to compile geometry shader: {}", geomPath));
    }

    const GLuint fs = compileStage(GL_FRAGMENT_SHADER, *fragSrc, fragPath);
    if (fs == 0) {
        glDeleteShader(vs);
        glDeleteShader(gs);
        throw std::runtime_error(std::format("Failed to compile fragment shader: {}", fragPath));
    }

    const std::array stages{vs, gs, fs};
    const GLuint handle = linkProgram(stages, std::format("{} + {} + {}", vertPath, geomPath, fragPath));
    if (handle == 0) {
        throw std::runtime_error(std::format("Failed to link shader: {} + {} + {}", vertPath, geomPath, fragPath));
    }

    return ShaderProgram(handle);
}

ShaderProgram ShaderProgram::loadFullscreen(std::string_view fragPath) {
    return load(kFullscreenVertPath, fragPath);
}

ShaderProgram ShaderProgram::loadShadowMap(std::string_view fragPath) {
    return load(kShadowMapVertPath, fragPath);
}

ShaderProgram ShaderProgram::loadCompute(std::string_view compPath) {
    ensureOpenGL45();

    const auto compSrc = readShaderFile(compPath);
    if (!compSrc) {
        std::println(stderr, "ERROR: {}", compSrc.error());
        throw std::runtime_error(std::format("Failed to read compute shader: {}", compPath));
    }

    const GLuint cs = compileStage(GL_COMPUTE_SHADER, *compSrc, compPath);
    if (cs == 0) {
        throw std::runtime_error(std::format("Failed to compile compute shader: {}", compPath));
    }

    const std::array stages{cs};
    const GLuint handle = linkProgram(stages, compPath);
    if (handle == 0) {
        throw std::runtime_error(std::format("Failed to link compute shader: {}", compPath));
    }

    return ShaderProgram(handle);
}

GLint ShaderProgram::uniformLocation(std::string_view name) const {
    if (program == 0) {
        return -1;
    }
    if (!uniformCache) {
        uniformCache = std::make_unique<UniformCache>();
    }
    if (const auto it = uniformCache->locations.find(name); it != uniformCache->locations.end()) {
        return it->second;
    }
    std::string key(name);
    const GLint loc = glGetUniformLocation(program, key.c_str());
    uniformCache->locations.emplace(std::move(key), loc);
    return loc;
}

void ShaderProgram::reset() noexcept {
    if (program != 0) {
        glDeleteProgram(std::exchange(program, 0u));
    }
    if (uniformCache) {
        uniformCache->locations.clear();
    }
}

void ShaderProgram::setUniformArray(std::string_view name, std::span<const int> values) const {
    if (values.empty()) {
        return;
    }
    if (const GLint loc = uniformLocation(name); loc != -1) {
        glUniform1iv(loc, static_cast<GLsizei>(values.size()), values.data());
    }
}

void ShaderProgram::setUniformArray(std::string_view name, std::span<const float> values) const {
    if (values.empty()) {
        return;
    }
    if (const GLint loc = uniformLocation(name); loc != -1) {
        glUniform1fv(loc, static_cast<GLsizei>(values.size()), values.data());
    }
}

void ShaderProgram::setUniformArray(std::string_view name, std::span<const glm::vec4> values) const {
    if (values.empty()) {
        return;
    }
    if (const GLint loc = uniformLocation(name); loc != -1) {
        glUniform4fv(loc, static_cast<GLsizei>(values.size()), &values[0][0]);
    }
}

void ShaderProgram::setUniformArray(std::string_view name, std::span<const glm::mat4> values) const {
    if (values.empty()) {
        return;
    }
    if (const GLint loc = uniformLocation(name); loc != -1) {
        glUniformMatrix4fv(loc, static_cast<GLsizei>(values.size()), GL_FALSE, &values[0][0][0]);
    }
}

void ShaderProgram::bindTexture(int unit, const char *uniformName, GLuint texId, bool generateMipmap) const {
    if (uniformName != nullptr) {
        setUniform(uniformName, unit);
    }
    glBindTextureUnit(static_cast<GLuint>(unit), texId);
    if (generateMipmap && texId != 0) {
        glGenerateTextureMipmap(texId);
    }
}

// ---------------------------------------------------------------------------
// Texture2D
// ---------------------------------------------------------------------------

Texture2D::~Texture2D() {
    reset();
}

Texture2D::Texture2D(Texture2D &&other) noexcept : handle(std::exchange(other.handle, 0u)) {}

Texture2D &Texture2D::operator=(Texture2D &&other) noexcept {
    if (this != &other) {
        reset();
        handle = std::exchange(other.handle, 0u);
    }
    return *this;
}

void Texture2D::createRGBA32F(int width, int height, GLint filter, bool allocateMipmaps) {
    reset();
    glCreateTextures(GL_TEXTURE_2D, 1, &handle);

    const bool usesMips = allocateMipmaps || isMipmapFilter(filter);
    const GLsizei levels = usesMips ? computeMipLevels(width, height) : 1;
    glTextureStorage2D(handle, levels, GL_RGBA32F, width, height);

    glTextureParameteri(handle, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTextureParameteri(handle, GL_TEXTURE_MAG_FILTER, magFilterForMinFilter(filter));
    glTextureParameteri(handle, GL_TEXTURE_MIN_FILTER, filter);
}

void Texture2D::createRGBA16F(int width, int height, GLint filter) {
    reset();
    glCreateTextures(GL_TEXTURE_2D, 1, &handle);
    glTextureStorage2D(handle, 1, GL_RGBA16F, width, height);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTextureParameteri(handle, GL_TEXTURE_MAG_FILTER, magFilterForMinFilter(filter));
    glTextureParameteri(handle, GL_TEXTURE_MIN_FILTER, filter);
}

void Texture2D::createRGBA8(int width, int height, GLint filter) {
    reset();
    glCreateTextures(GL_TEXTURE_2D, 1, &handle);
    glTextureStorage2D(handle, 1, GL_RGBA8, width, height);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTextureParameteri(handle, GL_TEXTURE_MAG_FILTER, magFilterForMinFilter(filter));
    glTextureParameteri(handle, GL_TEXTURE_MIN_FILTER, filter);
}

void Texture2D::createRG16(int width, int height, GLint filter) {
    reset();
    glCreateTextures(GL_TEXTURE_2D, 1, &handle);
    glTextureStorage2D(handle, 1, GL_RG16, width, height);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTextureParameteri(handle, GL_TEXTURE_MAG_FILTER, magFilterForMinFilter(filter));
    glTextureParameteri(handle, GL_TEXTURE_MIN_FILTER, filter);
}

void Texture2D::createDepth32F(int width, int height) {
    reset();
    glCreateTextures(GL_TEXTURE_2D, 1, &handle);
    glTextureStorage2D(handle, 1, GL_DEPTH_COMPONENT32F, width, height);

    glTextureParameteri(handle, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(handle, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    constexpr std::array<float, 4> kWhiteBorder{1.0f, 1.0f, 1.0f, 1.0f};
    glTextureParameterfv(handle, GL_TEXTURE_BORDER_COLOR, kWhiteBorder.data());

    // Core Profile depth textures default to (d, 0, 0, 1); swizzle so .r/.g/.b/.z all yield depth.
    constexpr std::array<GLint, 4> kDepthSwizzle{GL_RED, GL_RED, GL_RED, GL_ONE};
    glTextureParameteriv(handle, GL_TEXTURE_SWIZZLE_RGBA, kDepthSwizzle.data());
}

void Texture2D::createRGB8(int width, int height, const unsigned char *data) {
    reset();
    glCreateTextures(GL_TEXTURE_2D, 1, &handle);
    glTextureStorage2D(handle, 1, GL_RGB8, width, height);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTextureParameteri(handle, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(handle, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    if (data != nullptr) {
        glTextureSubImage2D(handle, 0, 0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, data);
    }
}

void Texture2D::setBorderColor(const glm::vec4 &color) const noexcept {
    if (handle != 0) {
        const std::array<float, 4> border{color.x, color.y, color.z, color.w};
        glTextureParameterfv(handle, GL_TEXTURE_BORDER_COLOR, border.data());
    }
}

void Texture2D::setFilter(GLint minFilter, GLint magFilter) const noexcept {
    if (handle != 0) {
        glTextureParameteri(handle, GL_TEXTURE_MIN_FILTER, minFilter);
        glTextureParameteri(handle, GL_TEXTURE_MAG_FILTER, magFilter);
    }
}

void Texture2D::generateMipmap() const noexcept {
    if (handle != 0) {
        glGenerateTextureMipmap(handle);
    }
}

void Texture2D::reset() noexcept {
    if (handle != 0) {
        const GLuint released = std::exchange(handle, 0u);
        glDeleteTextures(1, &released);
    }
}

// ---------------------------------------------------------------------------
// Texture2DArray
// ---------------------------------------------------------------------------

Texture2DArray::~Texture2DArray() {
    reset();
}

Texture2DArray::Texture2DArray(Texture2DArray &&other) noexcept : handle(std::exchange(other.handle, 0u)) {}

Texture2DArray &Texture2DArray::operator=(Texture2DArray &&other) noexcept {
    if (this != &other) {
        reset();
        handle = std::exchange(other.handle, 0u);
    }
    return *this;
}

void Texture2DArray::createStorage(GLenum internalFormat, int width, int height, int layers, bool isDepth) {
    reset();
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &handle);
    glTextureStorage3D(handle, 1, internalFormat, width, height, layers);
    glTextureParameteri(handle, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(handle, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTextureParameteri(handle, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    constexpr std::array<float, 4> kWhiteBorder{1.0f, 1.0f, 1.0f, 1.0f};
    glTextureParameterfv(handle, GL_TEXTURE_BORDER_COLOR, kWhiteBorder.data());

    if (isDepth) {
        constexpr std::array<float, 4> kWhiteBorder{1.0f, 1.0f, 1.0f, 1.0f};
        glTextureParameterfv(handle, GL_TEXTURE_BORDER_COLOR, kWhiteBorder.data());
        constexpr std::array<GLint, 4> kDepthSwizzle{GL_RED, GL_RED, GL_RED, GL_ONE};
        glTextureParameteriv(handle, GL_TEXTURE_SWIZZLE_RGBA, kDepthSwizzle.data());
    }
}

void Texture2DArray::createDepth32F(int width, int height, int layers) {
    createStorage(GL_DEPTH_COMPONENT32F, width, height, layers, true);
}

void Texture2DArray::createRGBA8(int width, int height, int layers) {
    createStorage(GL_RGBA8, width, height, layers, false);
}

void Texture2DArray::reset() noexcept {
    if (handle != 0) {
        const GLuint released = std::exchange(handle, 0u);
        glDeleteTextures(1, &released);
    }
}

// ---------------------------------------------------------------------------
// Sampler
// ---------------------------------------------------------------------------

Sampler::~Sampler() {
    reset();
}

Sampler::Sampler(Sampler &&other) noexcept : handle(std::exchange(other.handle, 0u)) {}

Sampler &Sampler::operator=(Sampler &&other) noexcept {
    if (this != &other) {
        reset();
        handle = std::exchange(other.handle, 0u);
    }
    return *this;
}

void Sampler::createShadowPCF() {
    reset();
    glCreateSamplers(1, &handle);
    glSamplerParameteri(handle, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glSamplerParameteri(handle, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glSamplerParameteri(handle, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glSamplerParameteri(handle, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    constexpr std::array<float, 4> kWhiteBorder{1.0f, 1.0f, 1.0f, 1.0f};
    glSamplerParameterfv(handle, GL_TEXTURE_BORDER_COLOR, kWhiteBorder.data());
    glSamplerParameteri(handle, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glSamplerParameteri(handle, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
}

void Sampler::createShadowNearest() {
    reset();
    glCreateSamplers(1, &handle);
    glSamplerParameteri(handle, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glSamplerParameteri(handle, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glSamplerParameteri(handle, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glSamplerParameteri(handle, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    constexpr std::array<float, 4> kWhiteBorder{1.0f, 1.0f, 1.0f, 1.0f};
    glSamplerParameterfv(handle, GL_TEXTURE_BORDER_COLOR, kWhiteBorder.data());
    glSamplerParameteri(handle, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glSamplerParameteri(handle, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
}

void Sampler::bind(GLuint unit) const noexcept {
    glBindSampler(unit, handle);
}

void Sampler::reset() noexcept {
    if (handle != 0) {
        const GLuint released = std::exchange(handle, 0u);
        glDeleteSamplers(1, &released);
    }
}

// ---------------------------------------------------------------------------
// Framebuffer
// ---------------------------------------------------------------------------

Framebuffer::~Framebuffer() {
    reset();
}

Framebuffer::Framebuffer(Framebuffer &&other) noexcept : handle(std::exchange(other.handle, 0u)) {}

Framebuffer &Framebuffer::operator=(Framebuffer &&other) noexcept {
    if (this != &other) {
        reset();
        handle = std::exchange(other.handle, 0u);
    }
    return *this;
}

void Framebuffer::create(GLuint depthTex, std::initializer_list<GLuint> colorTextures, bool checkStatus) {
    reset();
    glCreateFramebuffers(1, &handle);

    if (depthTex != 0) {
        glNamedFramebufferTexture(handle, GL_DEPTH_ATTACHMENT, depthTex, 0);
    }

    if (colorTextures.size() == 0uz) {
        glNamedFramebufferDrawBuffer(handle, GL_NONE);
        glNamedFramebufferReadBuffer(handle, GL_NONE);
    } else {
        std::vector<GLenum> drawBuffers;
        drawBuffers.reserve(colorTextures.size());
        int index = 0;
        for (GLuint tex : colorTextures) {
            const auto attachment = static_cast<GLenum>(GL_COLOR_ATTACHMENT0 + index);
            glNamedFramebufferTexture(handle, attachment, tex, 0);
            drawBuffers.push_back(attachment);
            index++;
        }
        glNamedFramebufferDrawBuffers(handle, static_cast<GLsizei>(drawBuffers.size()), drawBuffers.data());
    }

    if (checkStatus) {
        const GLenum status = glCheckNamedFramebufferStatus(handle, GL_FRAMEBUFFER);
        if (status == GL_FRAMEBUFFER_COMPLETE) {
            std::println("FBO OK");
        } else {
            std::println(stderr, "ERROR: Framebuffer incomplete (status=0x{:x})", status);
        }
    }
}

void Framebuffer::createLayeredDepthOnly(GLuint depthTexArray, bool checkStatus) {
    reset();
    glCreateFramebuffers(1, &handle);
    glNamedFramebufferTexture(handle, GL_DEPTH_ATTACHMENT, depthTexArray, 0);
    glNamedFramebufferDrawBuffer(handle, GL_NONE);
    glNamedFramebufferReadBuffer(handle, GL_NONE);

    if (checkStatus) {
        const GLenum status = glCheckNamedFramebufferStatus(handle, GL_FRAMEBUFFER);
        if (status != GL_FRAMEBUFFER_COMPLETE) {
            std::println(stderr, "ERROR: Layered depth-only framebuffer incomplete (status=0x{:x})", status);
        }
    }
}

void Framebuffer::attachDepthTexture(GLuint tex, int level) const noexcept {
    glNamedFramebufferTexture(handle, GL_DEPTH_ATTACHMENT, tex, level);
}

void Framebuffer::attachDepthLayer(GLuint texArray, int layer) const noexcept {
    glNamedFramebufferTextureLayer(handle, GL_DEPTH_ATTACHMENT, texArray, 0, layer);
}

void Framebuffer::attachColorTexture(GLuint tex, int attachment, int level) const noexcept {
    glNamedFramebufferTexture(handle, static_cast<GLenum>(GL_COLOR_ATTACHMENT0 + attachment), tex, level);
}

void Framebuffer::attachColorLayer(GLuint texArray, int layer, int attachment) const noexcept {
    glNamedFramebufferTextureLayer(handle, static_cast<GLenum>(GL_COLOR_ATTACHMENT0 + attachment), texArray, 0, layer);
}

void Framebuffer::reset() noexcept {
    if (handle != 0) {
        const GLuint released = std::exchange(handle, 0u);
        glDeleteFramebuffers(1, &released);
    }
}

// ---------------------------------------------------------------------------
// FullscreenQuad (VBO-less 3-vertex fullscreen triangle)
// ---------------------------------------------------------------------------

FullscreenQuad::~FullscreenQuad() {
    reset();
}

FullscreenQuad::FullscreenQuad(FullscreenQuad &&other) noexcept : vao(std::exchange(other.vao, 0u)) {}

FullscreenQuad &FullscreenQuad::operator=(FullscreenQuad &&other) noexcept {
    if (this != &other) {
        reset();
        vao = std::exchange(other.vao, 0u);
    }
    return *this;
}

void FullscreenQuad::init() {
    if (vao == 0) {
        glCreateVertexArrays(1, &vao);
    }
}

void FullscreenQuad::draw() const noexcept {
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

void FullscreenQuad::drawTexture(const ShaderProgram &shader, GLuint texture, int width, int height,
                                 bool generateMipmap) const {
    glDisable(GL_DEPTH_TEST);
    shader.use();
    shader.setUniform("width", width);
    shader.setUniform("height", height);
    shader.bindTexture(7, "image", texture, generateMipmap);
    draw();
    ShaderProgram::unbind();
}

void FullscreenQuad::reset() noexcept {
    if (vao != 0) {
        const GLuint released = std::exchange(vao, 0u);
        glDeleteVertexArrays(1, &released);
    }
}

// ---------------------------------------------------------------------------
// MeshBuffers (DSA + VAO with fixed attribute locations)
// ---------------------------------------------------------------------------

MeshBuffers::~MeshBuffers() {
    reset();
}

MeshBuffers::MeshBuffers(MeshBuffers &&other) noexcept
    : vao(std::exchange(other.vao, 0u)), vbos(std::exchange(other.vbos, {})),
      indexCount(std::exchange(other.indexCount, 0)) {}

MeshBuffers &MeshBuffers::operator=(MeshBuffers &&other) noexcept {
    if (this != &other) {
        reset();
        vao = std::exchange(other.vao, 0u);
        vbos = std::exchange(other.vbos, {});
        indexCount = std::exchange(other.indexCount, 0);
    }
    return *this;
}

void MeshBuffers::upload(const Mesh &mesh, GLenum usage) {
    if (vao == 0) {
        glCreateVertexArrays(1, &vao);
    }
    if (vbos[0] == 0) {
        glCreateBuffers(static_cast<GLsizei>(vbos.size()), vbos.data());
    }

    auto configureVec3Attrib = [this, usage](GLuint attribIndex, GLuint buffer, const auto &data,
                                             GLboolean normalized) {
        if (data.empty()) {
            glDisableVertexArrayAttrib(vao, attribIndex);
            return;
        }
        const auto bytes = std::as_bytes(std::span{data});
        glNamedBufferData(buffer, static_cast<GLsizeiptr>(bytes.size()), bytes.data(), usage);
        glVertexArrayVertexBuffer(vao, attribIndex, buffer, 0, static_cast<GLsizei>(3 * sizeof(float)));
        glVertexArrayAttribFormat(vao, attribIndex, 3, GL_FLOAT, normalized, 0);
        glVertexArrayAttribBinding(vao, attribIndex, attribIndex);
        glEnableVertexArrayAttrib(vao, attribIndex);
    };

    configureVec3Attrib(0u, vbos[0], mesh.getPointCloud(), GL_FALSE);
    configureVec3Attrib(1u, vbos[1], mesh.getNormalVector(), GL_TRUE);
    configureVec3Attrib(2u, vbos[2], mesh.getTextureCoords(), GL_FALSE);
    configureVec3Attrib(3u, vbos[3], mesh.getColors(), GL_FALSE);

    if (const auto &indices = mesh.getIndices(); !indices.empty()) {
        const auto bytes = std::as_bytes(std::span{indices});
        glNamedBufferData(vbos[4], static_cast<GLsizeiptr>(bytes.size()), bytes.data(), usage);
        glVertexArrayElementBuffer(vao, vbos[4]);
        indexCount = static_cast<GLsizei>(indices.size());
    } else {
        indexCount = 0;
    }
}

void MeshBuffers::draw(const ShaderProgram &shader, const Mesh &mesh, std::span<const Texture2D> textures) const {
    const int numberOfColors = mesh.getColorsSize();
    const bool textureFromImage = mesh.textureFromImage();
    const int numberOfTextures = std::min(mesh.getNumberOfTextures(), static_cast<int>(textures.size()));

    shader.setUniform("useTextureForColoring", textureFromImage);
    shader.setUniform("useMeshColor", numberOfColors > 0);

    if (textureFromImage) {
        for (int tex = 0; tex < numberOfTextures; tex++) {
            const std::string textureName = std::format("texture{}", tex);
            shader.bindTexture(2 + tex, textureName.c_str(), textures[static_cast<size_t>(tex)].id());
        }
    }

    drawGeometryOnly();
}

void MeshBuffers::drawGeometryOnly() const noexcept {
    if (vao == 0 || indexCount <= 0) {
        return;
    }
    glBindVertexArray(vao);
    glDrawElements(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT, nullptr);
}

void MeshBuffers::drawInstanced(GLsizei instanceCount) const noexcept {
    if (vao == 0 || indexCount <= 0 || instanceCount <= 0) {
        return;
    }
    glBindVertexArray(vao);
    glDrawElementsInstanced(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT, nullptr, instanceCount);
}

void MeshBuffers::reset() noexcept {
    if (vao != 0) {
        const GLuint released = std::exchange(vao, 0u);
        glDeleteVertexArrays(1, &released);
    }
    if (vbos[0] != 0) {
        glDeleteBuffers(static_cast<GLsizei>(vbos.size()), vbos.data());
        vbos.fill(0u);
    }
    indexCount = 0;
}

// ---------------------------------------------------------------------------
// AdjacencyMeshBuffers (position-welded GL_TRIANGLES_ADJACENCY via DSA)
// ---------------------------------------------------------------------------

namespace {

struct AdjPosKey {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::uint32_t z = 0;

    bool operator==(const AdjPosKey &) const = default;
    auto operator<=>(const AdjPosKey &) const = default;
};

struct AdjVertexKeyEntry {
    AdjPosKey key;
    std::uint32_t origIdx = 0;
};

struct AdjHalfEdge {
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
    std::uint32_t opp = 0;
    std::uint32_t triEdgeIdx = 0;
    std::uint8_t reversed = 0;
};

[[nodiscard]] std::uint32_t adjCanonicalFloatBits(float f) noexcept {
    return std::bit_cast<std::uint32_t>(f == 0.0f ? 0.0f : f);
}

} // namespace

AdjacencyMeshBuffers::~AdjacencyMeshBuffers() {
    reset();
}

AdjacencyMeshBuffers::AdjacencyMeshBuffers(AdjacencyMeshBuffers &&other) noexcept
    : vao(std::exchange(other.vao, 0u)), positionVbo(std::exchange(other.positionVbo, 0u)),
      adjacencyEbo(std::exchange(other.adjacencyEbo, 0u)), indexCount(std::exchange(other.indexCount, 0)) {}

AdjacencyMeshBuffers &AdjacencyMeshBuffers::operator=(AdjacencyMeshBuffers &&other) noexcept {
    if (this != &other) {
        reset();
        vao = std::exchange(other.vao, 0u);
        positionVbo = std::exchange(other.positionVbo, 0u);
        adjacencyEbo = std::exchange(other.adjacencyEbo, 0u);
        indexCount = std::exchange(other.indexCount, 0);
    }
    return *this;
}

void AdjacencyMeshBuffers::upload(const Mesh &mesh) {
    indexCount = 0;

    const auto &pts = mesh.getPointCloud();
    const auto &indices = mesh.getIndices();
    const size_t numVertices = pts.size() / 3uz;
    const size_t numTriangles = indices.size() / 3uz;
    if (numVertices == 0uz || numTriangles == 0uz) {
        return;
    }

    // Weld vertices sharing identical object-space positions so UV/normal seams do not create fake silhouette edges.
    std::vector<AdjVertexKeyEntry> sortedVerts;
    sortedVerts.reserve(numVertices);
    for (size_t i = 0uz; i < numVertices; i++) {
        sortedVerts.push_back(AdjVertexKeyEntry{
            .key = AdjPosKey{.x = adjCanonicalFloatBits(pts[i * 3uz + 0uz]),
                             .y = adjCanonicalFloatBits(pts[i * 3uz + 1uz]),
                             .z = adjCanonicalFloatBits(pts[i * 3uz + 2uz])},
            .origIdx = static_cast<std::uint32_t>(i),
        });
    }
    std::ranges::sort(sortedVerts, [](const AdjVertexKeyEntry &a, const AdjVertexKeyEntry &b) {
        if (a.key != b.key) {
            return a.key < b.key;
        }
        return a.origIdx < b.origIdx;
    });

    std::vector<std::uint32_t> weldId(numVertices, 0u);
    std::uint32_t canonicalIdx = sortedVerts[0].origIdx;
    weldId[canonicalIdx] = canonicalIdx;
    for (size_t i = 1uz; i < sortedVerts.size(); i++) {
        if (sortedVerts[i].key != sortedVerts[i - 1uz].key) {
            canonicalIdx = sortedVerts[i].origIdx;
        }
        weldId[sortedVerts[i].origIdx] = canonicalIdx;
    }

    // Filter degenerate triangles and build directed half-edges.
    std::vector<std::array<std::uint32_t, 3>> validTris;
    std::vector<AdjHalfEdge> halfEdges;
    validTris.reserve(numTriangles);
    halfEdges.reserve(numTriangles * 3uz);

    for (size_t t = 0uz; t < numTriangles; t++) {
        const int i0 = indices[t * 3uz + 0uz];
        const int i1 = indices[t * 3uz + 1uz];
        const int i2 = indices[t * 3uz + 2uz];
        if (i0 < 0 || i1 < 0 || i2 < 0 || std::cmp_greater_equal(i0, numVertices) ||
            std::cmp_greater_equal(i1, numVertices) || std::cmp_greater_equal(i2, numVertices)) {
            continue;
        }

        const std::uint32_t w0 = weldId[static_cast<size_t>(i0)];
        const std::uint32_t w1 = weldId[static_cast<size_t>(i1)];
        const std::uint32_t w2 = weldId[static_cast<size_t>(i2)];
        if (w0 == w1 || w1 == w2 || w2 == w0) {
            continue;
        }

        const auto validIdx = static_cast<std::uint32_t>(validTris.size());
        validTris.push_back({w0, w1, w2});

        const auto pushEdge = [&halfEdges, validIdx](std::uint32_t a, std::uint32_t b, std::uint32_t opp,
                                                     std::uint32_t localEdge) {
            halfEdges.push_back(AdjHalfEdge{
                .lo = std::min(a, b),
                .hi = std::max(a, b),
                .opp = opp,
                .triEdgeIdx = validIdx * 3u + localEdge,
                .reversed = static_cast<std::uint8_t>(a > b ? 1u : 0u),
            });
        };
        pushEdge(w0, w1, w2, 0u);
        pushEdge(w1, w2, w0, 1u);
        pushEdge(w2, w0, w1, 2u);
    }

    if (validTris.empty()) {
        return;
    }

    // 1-to-1 opposite-direction half-edge pairing (non-manifold extras safely stay as boundary sentinels).
    std::vector<std::uint32_t> adjOpp(validTris.size() * 3uz, 0u);
    for (size_t t = 0uz; t < validTris.size(); t++) {
        adjOpp[t * 3uz + 0uz] = validTris[t][0];
        adjOpp[t * 3uz + 1uz] = validTris[t][1];
        adjOpp[t * 3uz + 2uz] = validTris[t][2];
    }

    std::ranges::sort(halfEdges, [](const AdjHalfEdge &a, const AdjHalfEdge &b) {
        if (a.lo != b.lo) {
            return a.lo < b.lo;
        }
        if (a.hi != b.hi) {
            return a.hi < b.hi;
        }
        return a.reversed < b.reversed;
    });

    for (size_t start = 0uz; start < halfEdges.size();) {
        const std::uint32_t lo = halfEdges[start].lo;
        const std::uint32_t hi = halfEdges[start].hi;
        size_t end = start;
        size_t mid = start;
        while (end < halfEdges.size() && halfEdges[end].lo == lo && halfEdges[end].hi == hi) {
            if (halfEdges[end].reversed == 0u) {
                mid = end + 1uz;
            }
            end++;
        }

        const size_t pairCount = std::min(mid - start, end - mid);
        for (size_t k = 0uz; k < pairCount; k++) {
            const AdjHalfEdge &fwd = halfEdges[start + k];
            const AdjHalfEdge &rev = halfEdges[mid + k];
            adjOpp[fwd.triEdgeIdx] = rev.opp;
            adjOpp[rev.triEdgeIdx] = fwd.opp;
        }
        start = end;
    }

    std::vector<std::uint32_t> adjIndices;
    adjIndices.reserve(validTris.size() * 6uz);
    for (size_t t = 0uz; t < validTris.size(); t++) {
        const auto &tri = validTris[t];
        adjIndices.push_back(tri[0]);
        adjIndices.push_back(adjOpp[t * 3uz + 0uz]);
        adjIndices.push_back(tri[1]);
        adjIndices.push_back(adjOpp[t * 3uz + 1uz]);
        adjIndices.push_back(tri[2]);
        adjIndices.push_back(adjOpp[t * 3uz + 2uz]);
    }

    if (vao == 0) {
        glCreateVertexArrays(1, &vao);
    }
    if (positionVbo == 0) {
        glCreateBuffers(1, &positionVbo);
    }
    if (adjacencyEbo == 0) {
        glCreateBuffers(1, &adjacencyEbo);
    }

    const auto posBytes = std::as_bytes(std::span{pts});
    glNamedBufferData(positionVbo, static_cast<GLsizeiptr>(posBytes.size()), posBytes.data(), GL_STATIC_DRAW);
    glVertexArrayVertexBuffer(vao, 0u, positionVbo, 0, static_cast<GLsizei>(3 * sizeof(float)));
    glVertexArrayAttribFormat(vao, 0u, 3, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(vao, 0u, 0u);
    glEnableVertexArrayAttrib(vao, 0u);

    const auto idxBytes = std::as_bytes(std::span{adjIndices});
    glNamedBufferData(adjacencyEbo, static_cast<GLsizeiptr>(idxBytes.size()), idxBytes.data(), GL_STATIC_DRAW);
    glVertexArrayElementBuffer(vao, adjacencyEbo);
    indexCount = static_cast<GLsizei>(adjIndices.size());
}

void AdjacencyMeshBuffers::draw() const noexcept {
    if (vao == 0 || indexCount <= 0) {
        return;
    }
    glBindVertexArray(vao);
    glDrawElements(GL_TRIANGLES_ADJACENCY, indexCount, GL_UNSIGNED_INT, nullptr);
    glBindVertexArray(0);
}

void AdjacencyMeshBuffers::reset() noexcept {
    if (vao != 0) {
        const GLuint released = std::exchange(vao, 0u);
        glDeleteVertexArrays(1, &released);
    }
    if (positionVbo != 0) {
        const GLuint released = std::exchange(positionVbo, 0u);
        glDeleteBuffers(1, &released);
    }
    if (adjacencyEbo != 0) {
        const GLuint released = std::exchange(adjacencyEbo, 0u);
        glDeleteBuffers(1, &released);
    }
    indexCount = 0;
}
