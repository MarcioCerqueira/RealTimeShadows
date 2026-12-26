#ifndef GL_RESOURCES_H
#define GL_RESOURCES_H

#include <array>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <source_location>
#include <span>
#include <string_view>
#include <type_traits>
#include <GL/glew.h>
#include <glm/glm.hpp>

class Mesh;

template <typename T>
concept GLUniformValue = std::same_as<T, int> || std::same_as<T, bool> || std::same_as<T, float> ||
                         std::same_as<T, glm::vec2> || std::same_as<T, glm::vec3> || std::same_as<T, glm::vec4> ||
                         std::same_as<T, glm::mat3> || std::same_as<T, glm::mat4>;

int printOpenGLError(std::source_location location = std::source_location::current());

class ShaderProgram {
  public:
    ShaderProgram();
    ~ShaderProgram();

    ShaderProgram(const ShaderProgram &) = delete;
    ShaderProgram &operator=(const ShaderProgram &) = delete;
    ShaderProgram(ShaderProgram &&other) noexcept;
    ShaderProgram &operator=(ShaderProgram &&other) noexcept;

    [[nodiscard]] static ShaderProgram load(std::string_view vertPath, std::string_view fragPath);
    [[nodiscard]] static ShaderProgram load(std::string_view vertPath, std::string_view geomPath,
                                            std::string_view fragPath);
    [[nodiscard]] static ShaderProgram loadFullscreen(std::string_view fragPath);
    [[nodiscard]] static ShaderProgram loadShadowMap(std::string_view fragPath);
    [[nodiscard]] static ShaderProgram loadCompute(std::string_view compPath);

    void use() const noexcept { glUseProgram(program); }
    static void unbind() noexcept { glUseProgram(0); }

    [[nodiscard]] GLuint id() const noexcept { return program; }
    [[nodiscard]] explicit operator bool() const noexcept { return program != 0; }
    void reset() noexcept;

    [[nodiscard]] GLint uniformLocation(std::string_view name) const;
    [[nodiscard]] GLint attribLocation(const char *name) const noexcept { return glGetAttribLocation(program, name); }

    void setUniform(std::string_view name, const GLUniformValue auto &value) const {
        const GLint loc = uniformLocation(name);
        if (loc == -1) {
            return;
        }
        using T = std::remove_cvref_t<decltype(value)>;
        if constexpr (std::same_as<T, int>) {
            glUniform1i(loc, value);
        } else if constexpr (std::same_as<T, bool>) {
            glUniform1i(loc, value ? 1 : 0);
        } else if constexpr (std::same_as<T, float>) {
            glUniform1f(loc, value);
        } else if constexpr (std::same_as<T, glm::vec2>) {
            glUniform2f(loc, value.x, value.y);
        } else if constexpr (std::same_as<T, glm::vec3>) {
            glUniform3f(loc, value.x, value.y, value.z);
        } else if constexpr (std::same_as<T, glm::vec4>) {
            glUniform4f(loc, value.x, value.y, value.z, value.w);
        } else if constexpr (std::same_as<T, glm::mat3>) {
            glUniformMatrix3fv(loc, 1, GL_FALSE, &value[0][0]);
        } else if constexpr (std::same_as<T, glm::mat4>) {
            glUniformMatrix4fv(loc, 1, GL_FALSE, &value[0][0]);
        }
    }

    void setUniformArray(std::string_view name, std::span<const int> values) const;
    void setUniformArray(std::string_view name, std::span<const float> values) const;
    void setUniformArray(std::string_view name, std::span<const glm::vec4> values) const;
    void setUniformArray(std::string_view name, std::span<const glm::mat4> values) const;

    void bindTexture(int unit, const char *uniformName, GLuint texId, bool generateMipmap = false) const;

  private:
    struct UniformCache;
    explicit ShaderProgram(GLuint program) noexcept;
    GLuint program = 0;
    mutable std::unique_ptr<UniformCache> uniformCache;
};

class Texture2D {
  public:
    Texture2D() = default;
    ~Texture2D();

    Texture2D(const Texture2D &) = delete;
    Texture2D &operator=(const Texture2D &) = delete;
    Texture2D(Texture2D &&other) noexcept;
    Texture2D &operator=(Texture2D &&other) noexcept;

    void createRGBA32F(int width, int height, GLint filter = GL_LINEAR_MIPMAP_LINEAR, bool allocateMipmaps = false);
    void createRGBA16F(int width, int height, GLint filter = GL_NEAREST);
    void createRGBA8(int width, int height, GLint filter = GL_NEAREST);
    void createRG16(int width, int height, GLint filter = GL_NEAREST);
    void createDepth32F(int width, int height);
    void createRGB8(int width, int height, const unsigned char *data);
    void setBorderColor(const glm::vec4 &color) const noexcept;
    void setFilter(GLint minFilter, GLint magFilter) const noexcept;
    void generateMipmap() const noexcept;

    [[nodiscard]] GLuint id() const noexcept { return handle; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle != 0; }
    void reset() noexcept;

  private:
    GLuint handle = 0;
};

class Texture2DArray {
  public:
    Texture2DArray() = default;
    ~Texture2DArray();

    Texture2DArray(const Texture2DArray &) = delete;
    Texture2DArray &operator=(const Texture2DArray &) = delete;
    Texture2DArray(Texture2DArray &&other) noexcept;
    Texture2DArray &operator=(Texture2DArray &&other) noexcept;

    void createDepth32F(int width, int height, int layers);
    void createRGBA8(int width, int height, int layers);

    [[nodiscard]] GLuint id() const noexcept { return handle; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle != 0; }
    void reset() noexcept;

  private:
    void createStorage(GLenum internalFormat, int width, int height, int layers, bool isDepth);
    GLuint handle = 0;
};

class Sampler {
  public:
    Sampler() = default;
    ~Sampler();

    Sampler(const Sampler &) = delete;
    Sampler &operator=(const Sampler &) = delete;
    Sampler(Sampler &&other) noexcept;
    Sampler &operator=(Sampler &&other) noexcept;

    void createShadowPCF();
    void createShadowNearest();
    void bind(GLuint unit) const noexcept;

    [[nodiscard]] GLuint id() const noexcept { return handle; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle != 0; }
    void reset() noexcept;

  private:
    GLuint handle = 0;
};

class Framebuffer {
  public:
    Framebuffer() = default;
    ~Framebuffer();

    Framebuffer(const Framebuffer &) = delete;
    Framebuffer &operator=(const Framebuffer &) = delete;
    Framebuffer(Framebuffer &&other) noexcept;
    Framebuffer &operator=(Framebuffer &&other) noexcept;

    void create(GLuint depthTex, std::initializer_list<GLuint> colorTextures, bool checkStatus = false);
    void createLayeredDepthOnly(GLuint depthTexArray, bool checkStatus = false);
    void bind() const noexcept { glBindFramebuffer(GL_FRAMEBUFFER, handle); }
    static void unbind() noexcept { glBindFramebuffer(GL_FRAMEBUFFER, 0); }

    void attachDepthTexture(GLuint tex, int level = 0) const noexcept;
    void attachDepthLayer(GLuint texArray, int layer) const noexcept;
    void attachColorTexture(GLuint tex, int attachment = 0, int level = 0) const noexcept;
    void attachColorLayer(GLuint texArray, int layer, int attachment = 0) const noexcept;

    [[nodiscard]] GLuint id() const noexcept { return handle; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle != 0; }
    void reset() noexcept;

  private:
    GLuint handle = 0;
};

class FullscreenQuad {
  public:
    FullscreenQuad() = default;
    ~FullscreenQuad();

    FullscreenQuad(const FullscreenQuad &) = delete;
    FullscreenQuad &operator=(const FullscreenQuad &) = delete;
    FullscreenQuad(FullscreenQuad &&other) noexcept;
    FullscreenQuad &operator=(FullscreenQuad &&other) noexcept;

    void init();
    void draw() const noexcept;
    void drawTexture(const ShaderProgram &shader, GLuint texture, int width, int height,
                     bool generateMipmap = false) const;
    void reset() noexcept;

  private:
    GLuint vao = 0;
};

class MeshBuffers {
  public:
    MeshBuffers() = default;
    ~MeshBuffers();

    MeshBuffers(const MeshBuffers &) = delete;
    MeshBuffers &operator=(const MeshBuffers &) = delete;
    MeshBuffers(MeshBuffers &&other) noexcept;
    MeshBuffers &operator=(MeshBuffers &&other) noexcept;

    void upload(const Mesh &mesh, GLenum usage = GL_STATIC_DRAW);
    void draw(const ShaderProgram &shader, const Mesh &mesh, std::span<const Texture2D> textures) const;
    void drawGeometryOnly() const noexcept;
    void drawInstanced(GLsizei instanceCount) const noexcept;
    void reset() noexcept;

  private:
    GLuint vao = 0;
    std::array<GLuint, 5> vbos = {};
    GLsizei indexCount = 0;
};

class AdjacencyMeshBuffers {
  public:
    AdjacencyMeshBuffers() = default;
    ~AdjacencyMeshBuffers();

    AdjacencyMeshBuffers(const AdjacencyMeshBuffers &) = delete;
    AdjacencyMeshBuffers &operator=(const AdjacencyMeshBuffers &) = delete;
    AdjacencyMeshBuffers(AdjacencyMeshBuffers &&other) noexcept;
    AdjacencyMeshBuffers &operator=(AdjacencyMeshBuffers &&other) noexcept;

    void upload(const Mesh &mesh);
    void draw() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return indexCount <= 0; }
    void reset() noexcept;

  private:
    GLuint vao = 0;
    GLuint positionVbo = 0;
    GLuint adjacencyEbo = 0;
    GLsizei indexCount = 0;
};

#endif
