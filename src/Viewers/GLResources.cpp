#include "Viewers/GLResources.h"

#include <algorithm>
#include <charconv>
#include <compare>
#include <concepts>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>
#include "Scene/Mesh.h"

namespace {

constexpr std::string_view kFullscreenVertPath = "Shaders/Common/FullscreenQuad.vert";
constexpr std::string_view kShadowMapVertPath = "Shaders/Common/ShadowMap.vert";

struct GLVersion {
    int major = 0;
    int minor = 0;

    auto operator<=>(const GLVersion &) const = default;
};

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
        std::println("{} InfoLog:\n{}\n", label, infoLog.c_str());
    }
    printOpenGLError();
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

std::expected<GLVersion, std::string> getGlVersion() {
    const auto *verstr = reinterpret_cast<const char *>(glGetString(GL_VERSION));
    if (verstr == nullptr) {
        return std::unexpected("Invalid GL_VERSION format!!!");
    }

    const std::string_view versionView(verstr);
    const char *const end = versionView.data() + versionView.size();
    GLVersion version;

    const auto [majorEnd, majorEc] =
        std::from_chars(versionView.data(), end, version.major); // NOLINT(bugprone-suspicious-stringview-data-usage)
    if (majorEc != std::errc{} || majorEnd == end || *majorEnd != '.') {
        return std::unexpected("Invalid GL_VERSION format!!!");
    }

    if (const auto [minorEnd, minorEc] = std::from_chars(majorEnd + 1, end, version.minor); minorEc != std::errc{}) {
        return std::unexpected("Invalid GL_VERSION format!!!");
    }

    return version;
}

void ensureOpenGL2() {
    static bool versionChecked = false;
    if (versionChecked) {
        return;
    }
    if (const auto version = getGlVersion(); version) {
        std::println("GL_VERSION major={} minor={}", version->major, version->minor);
        if (*version < GLVersion{.major = 2, .minor = 0}) {
            throw std::runtime_error("Support for OpenGL 2.0 is required for this demo.");
        }
    } else {
        std::println(stderr, "{}", version.error());
        throw std::runtime_error("Support for OpenGL 2.0 is required for this demo.");
    }
    versionChecked = true;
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

int printOpenGLError(std::source_location location) {
    GLenum glErr = glGetError();
    int retCode = 0;

    while (glErr != GL_NO_ERROR) {
        const GLubyte *errStr = gluErrorString(glErr);
        std::println("glError in file {} @ line {}: {}", location.file_name(), location.line(),
                     errStr != nullptr ? reinterpret_cast<const char *>(errStr) : "unknown error");
        retCode = 1;
        glErr = glGetError();
    }
    return retCode;
}

// ---------------------------------------------------------------------------
// ShaderProgram
// ---------------------------------------------------------------------------

ShaderProgram::~ShaderProgram() {
    reset();
}

ShaderProgram::ShaderProgram(ShaderProgram &&other) noexcept : program(std::exchange(other.program, 0u)) {}

ShaderProgram &ShaderProgram::operator=(ShaderProgram &&other) noexcept {
    if (this != &other) {
        reset();
        program = std::exchange(other.program, 0u);
    }
    return *this;
}

ShaderProgram ShaderProgram::load(std::string_view vertPath, std::string_view fragPath) {
    ensureOpenGL2();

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

    const GLuint handle = compileAndLinkProgram(*vertSrc, *fragSrc);
    if (handle == 0) {
        throw std::runtime_error(std::format("Failed to compile/link shader: {} + {}", vertPath, fragPath));
    }

    glUseProgram(0);
    return ShaderProgram(handle);
}

ShaderProgram ShaderProgram::loadFullscreen(std::string_view fragPath) {
    return load(kFullscreenVertPath, fragPath);
}

ShaderProgram ShaderProgram::loadShadowMap(std::string_view fragPath) {
    return load(kShadowMapVertPath, fragPath);
}

void ShaderProgram::reset() noexcept {
    if (program != 0) {
        glDeleteProgram(std::exchange(program, 0u));
    }
}

void ShaderProgram::setUniformArray(const char *name, std::span<const int> values) const noexcept {
    if (!values.empty()) {
        glUniform1iv(uniformLocation(name), static_cast<GLsizei>(values.size()), values.data());
    }
}

void ShaderProgram::setUniformArray(const char *name, std::span<const float> values) const noexcept {
    if (!values.empty()) {
        glUniform1fv(uniformLocation(name), static_cast<GLsizei>(values.size()), values.data());
    }
}

void ShaderProgram::setUniformArray(const char *name, std::span<const glm::vec4> values) const noexcept {
    if (!values.empty()) {
        glUniform4fv(uniformLocation(name), static_cast<GLsizei>(values.size()), &values[0][0]);
    }
}

void ShaderProgram::setUniformArray(const char *name, std::span<const glm::mat4> values) const noexcept {
    if (!values.empty()) {
        glUniformMatrix4fv(uniformLocation(name), static_cast<GLsizei>(values.size()), GL_FALSE, &values[0][0][0]);
    }
}

void ShaderProgram::bindTexture(int unit, const char *uniformName, GLuint texId, GLenum target,
                                bool generateMipmap) const noexcept {
    glUniform1i(uniformLocation(uniformName), unit);
    glActiveTexture(static_cast<GLenum>(GL_TEXTURE0 + unit));
    glBindTexture(target, texId);
    if (generateMipmap) {
        glGenerateMipmap(target);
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

void Texture2D::ensureCreated() noexcept {
    if (handle == 0) {
        glGenTextures(1, &handle);
    }
}

void Texture2D::createRGBA32F(int width, int height, GLint filter) {
    ensureCreated();
    glBindTexture(GL_TEXTURE_2D, handle);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_GENERATE_MIPMAP, GL_TRUE);
    glTexEnvf(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, width, height, 0, GL_RGBA, GL_FLOAT, nullptr);
    glGenerateMipmap(GL_TEXTURE_2D);
}

void Texture2D::createDepth32F(int width, int height) {
    ensureCreated();
    glBindTexture(GL_TEXTURE_2D, handle);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F_NV, width, height, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
}

void Texture2D::createRGB8(int width, int height, const unsigned char *data) {
    ensureCreated();
    glBindTexture(GL_TEXTURE_2D, handle);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexEnvf(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, data);
}

void Texture2D::generateMipmap() const noexcept {
    glBindTexture(GL_TEXTURE_2D, handle);
    glGenerateMipmap(GL_TEXTURE_2D);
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

void Texture2DArray::createStorage(GLenum internalFormat, int width, int height, int layers) {
    if (handle == 0) {
        glGenTextures(1, &handle);
    }
    glBindTexture(GL_TEXTURE_2D_ARRAY, handle);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, internalFormat, width, height, layers);
}

void Texture2DArray::createDepth32F(int width, int height, int layers) {
    createStorage(GL_DEPTH_COMPONENT32F_NV, width, height, layers);
}

void Texture2DArray::createRGBA8(int width, int height, int layers) {
    createStorage(GL_RGBA8, width, height, layers);
}

void Texture2DArray::reset() noexcept {
    if (handle != 0) {
        const GLuint released = std::exchange(handle, 0u);
        glDeleteTextures(1, &released);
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
    if (handle == 0) {
        glGenFramebuffers(1, &handle);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, handle);
    if (depthTex != 0) {
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depthTex, 0);
    }

    std::vector<GLenum> drawBuffers;
    drawBuffers.reserve(colorTextures.size());
    int index = 0;
    for (GLuint tex : colorTextures) {
        const auto attachment = static_cast<GLenum>(GL_COLOR_ATTACHMENT0 + index);
        glFramebufferTexture2D(GL_FRAMEBUFFER, attachment, GL_TEXTURE_2D, tex, 0);
        drawBuffers.push_back(attachment);
        index++;
    }

    if (drawBuffers.size() > 1uz) {
        glDrawBuffers(static_cast<GLsizei>(drawBuffers.size()), drawBuffers.data());
    }

    if (checkStatus && glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
        std::println("FBO OK");
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Framebuffer::attachDepthTexture(GLuint tex, int level) const noexcept {
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, tex, level);
}

void Framebuffer::attachDepthLayer(GLuint texArray, int layer) const noexcept {
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, texArray, 0, layer);
}

void Framebuffer::attachColorTexture(GLuint tex, int attachment, int level) const noexcept {
    glFramebufferTexture2D(GL_FRAMEBUFFER, static_cast<GLenum>(GL_COLOR_ATTACHMENT0 + attachment), GL_TEXTURE_2D, tex,
                           level);
}

void Framebuffer::attachColorLayer(GLuint texArray, int layer, int attachment) const noexcept {
    glFramebufferTextureLayer(GL_FRAMEBUFFER, static_cast<GLenum>(GL_COLOR_ATTACHMENT0 + attachment), texArray, 0,
                              layer);
}

void Framebuffer::reset() noexcept {
    if (handle != 0) {
        const GLuint released = std::exchange(handle, 0u);
        glDeleteFramebuffers(1, &released);
    }
}

// ---------------------------------------------------------------------------
// FullscreenQuad
// ---------------------------------------------------------------------------

FullscreenQuad::~FullscreenQuad() {
    reset();
}

FullscreenQuad::FullscreenQuad(FullscreenQuad &&other) noexcept
    : vbo(std::exchange(other.vbo, 0u)), ibo(std::exchange(other.ibo, 0u)) {}

FullscreenQuad &FullscreenQuad::operator=(FullscreenQuad &&other) noexcept {
    if (this != &other) {
        reset();
        vbo = std::exchange(other.vbo, 0u);
        ibo = std::exchange(other.ibo, 0u);
    }
    return *this;
}

void FullscreenQuad::init() {
    if (vbo != 0) {
        return;
    }

    auto createStaticBuffer = [](GLuint &buffer, GLenum target, const auto &data) static {
        const auto bytes = std::as_bytes(std::span{data});
        glGenBuffers(1, &buffer);
        glBindBuffer(target, buffer);
        glBufferData(target, static_cast<GLsizeiptr>(bytes.size()), bytes.data(), GL_STATIC_DRAW);
    };

    constexpr std::array quadCoords{-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
    createStaticBuffer(vbo, GL_ARRAY_BUFFER, quadCoords);

    constexpr auto quadElements = std::to_array<GLuint>({3, 1, 0, 2, 3, 0});
    createStaticBuffer(ibo, GL_ELEMENT_ARRAY_BUFFER, quadElements);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
}

void FullscreenQuad::draw(const ShaderProgram &shader) const noexcept {
    const GLint attributeTexcoord = shader.attribLocation("texcoord");
    glEnableVertexAttribArray(attributeTexcoord);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glVertexAttribPointer(attributeTexcoord, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, nullptr);

    glDisableVertexAttribArray(attributeTexcoord);
}

void FullscreenQuad::drawTexture(const ShaderProgram &shader, GLuint texture, int width, int height,
                                 bool generateMipmap) const noexcept {
    shader.use();
    shader.setUniform("width", width);
    shader.setUniform("height", height);
    shader.bindTexture(7, "image", texture, GL_TEXTURE_2D, generateMipmap);
    draw(shader);
    glActiveTexture(GL_TEXTURE7);
    glDisable(GL_TEXTURE_2D);
    ShaderProgram::unbind();
}

void FullscreenQuad::reset() noexcept {
    for (GLuint *buffer : std::array{&vbo, &ibo}) {
        if (*buffer != 0) {
            const GLuint released = std::exchange(*buffer, 0u);
            glDeleteBuffers(1, &released);
        }
    }
}

// ---------------------------------------------------------------------------
// MeshBuffers
// ---------------------------------------------------------------------------

MeshBuffers::~MeshBuffers() {
    reset();
}

MeshBuffers::MeshBuffers(MeshBuffers &&other) noexcept : vbos(std::exchange(other.vbos, {})) {}

MeshBuffers &MeshBuffers::operator=(MeshBuffers &&other) noexcept {
    if (this != &other) {
        reset();
        vbos = std::exchange(other.vbos, {});
    }
    return *this;
}

void MeshBuffers::upload(const Mesh &mesh, GLenum usage) {
    if (vbos[0] == 0) {
        glGenBuffers(static_cast<GLsizei>(vbos.size()), vbos.data());
    }

    auto uploadBuffer = [usage](GLenum target, GLuint vbo, const auto &buffer) {
        const auto bytes = std::as_bytes(std::span{buffer});
        glBindBuffer(target, vbo);
        glBufferData(target, static_cast<GLsizeiptr>(bytes.size()), bytes.data(), usage);
    };

    uploadBuffer(GL_ARRAY_BUFFER, vbos[0], mesh.getPointCloud());
    uploadBuffer(GL_ARRAY_BUFFER, vbos[1], mesh.getNormalVector());

    if (const auto &texCoords = mesh.getTextureCoords(); !texCoords.empty()) {
        uploadBuffer(GL_ARRAY_BUFFER, vbos[2], texCoords);
    }
    if (const auto &colors = mesh.getColors(); !colors.empty()) {
        uploadBuffer(GL_ARRAY_BUFFER, vbos[3], colors);
    }
    if (const auto &indices = mesh.getIndices(); !indices.empty()) {
        uploadBuffer(GL_ELEMENT_ARRAY_BUFFER, vbos[4], indices);
    }
}

void MeshBuffers::draw(const ShaderProgram &shader, const Mesh &mesh, std::span<const Texture2D> textures) const {
    const int numberOfIndices = mesh.getIndicesSize();
    const int numberOfTexCoords = mesh.getTextureCoordsSize();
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

    const GLint attributeVert = shader.attribLocation("vertex");
    glEnableVertexAttribArray(attributeVert);
    glBindBuffer(GL_ARRAY_BUFFER, vbos[0]);
    glVertexAttribPointer(attributeVert, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

    const GLint attributeNorm = shader.attribLocation("normal");
    glEnableVertexAttribArray(attributeNorm);
    glBindBuffer(GL_ARRAY_BUFFER, vbos[1]);
    glVertexAttribPointer(attributeNorm, 3, GL_FLOAT, GL_TRUE, 0, nullptr);

    GLint attributeUv = -1;
    if (numberOfTexCoords > 0) {
        attributeUv = shader.attribLocation("uv");
        glEnableVertexAttribArray(attributeUv);
        glBindBuffer(GL_ARRAY_BUFFER, vbos[2]);
        glVertexAttribPointer(attributeUv, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    }

    GLint attributeColor = -1;
    if (numberOfColors > 0) {
        attributeColor = shader.attribLocation("color");
        glEnableVertexAttribArray(attributeColor);
        glBindBuffer(GL_ARRAY_BUFFER, vbos[3]);
        glVertexAttribPointer(attributeColor, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    }

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, vbos[4]);
    glDrawElements(GL_TRIANGLES, numberOfIndices, GL_UNSIGNED_INT, nullptr);

    glDisableVertexAttribArray(attributeVert);
    glDisableVertexAttribArray(attributeNorm);

    if (numberOfTexCoords > 0) {
        glDisableVertexAttribArray(attributeUv);
    }
    if (numberOfColors > 0) {
        glDisableVertexAttribArray(attributeColor);
    }

    if (textureFromImage) {
        for (int tex = 0; tex < numberOfTextures; tex++) {
            glActiveTexture(static_cast<GLenum>(GL_TEXTURE2 + tex));
            glDisable(GL_TEXTURE_2D);
        }
    }
}

void MeshBuffers::reset() noexcept {
    if (vbos[0] != 0) {
        glDeleteBuffers(static_cast<GLsizei>(vbos.size()), vbos.data());
        vbos.fill(0u);
    }
}
