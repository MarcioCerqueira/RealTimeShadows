#ifndef GL_RESOURCES_H
#define GL_RESOURCES_H

#include <array>
#include <concepts>
#include <initializer_list>
#include <source_location>
#include <span>
#include <string_view>
#include <type_traits>
#include <GL/glew.h>
#include <GL/glut.h>
#include <glm/glm.hpp>

class Mesh;

template <typename T>
concept GLUniformValue = std::same_as<T, int> || std::same_as<T, bool> || std::same_as<T, float> ||
                         std::same_as<T, glm::vec2> || std::same_as<T, glm::vec3> || std::same_as<T, glm::vec4> ||
                         std::same_as<T, glm::mat3> || std::same_as<T, glm::mat4>;

int printOpenGLError(std::source_location location = std::source_location::current());

class ShaderProgram {
  public:
    ShaderProgram() = default;
    ~ShaderProgram();

    ShaderProgram(const ShaderProgram &) = delete;
    ShaderProgram &operator=(const ShaderProgram &) = delete;
    ShaderProgram(ShaderProgram &&other) noexcept;
    ShaderProgram &operator=(ShaderProgram &&other) noexcept;

    [[nodiscard]] static ShaderProgram load(std::string_view vertPath, std::string_view fragPath);
    [[nodiscard]] static ShaderProgram loadFullscreen(std::string_view fragPath);
    [[nodiscard]] static ShaderProgram loadShadowMap(std::string_view fragPath);

    void use() const noexcept { glUseProgram(program); }
    static void unbind() noexcept { glUseProgram(0); }

    [[nodiscard]] GLuint id() const noexcept { return program; }
    [[nodiscard]] explicit operator bool() const noexcept { return program != 0; }
    void reset() noexcept;

    [[nodiscard]] GLint uniformLocation(const char *name) const noexcept { return glGetUniformLocation(program, name); }
    [[nodiscard]] GLint attribLocation(const char *name) const noexcept { return glGetAttribLocation(program, name); }

    void setUniform(const char *name, const GLUniformValue auto &value) const noexcept {
        const GLint loc = uniformLocation(name);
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

    void setUniformArray(const char *name, std::span<const int> values) const noexcept;
    void setUniformArray(const char *name, std::span<const float> values) const noexcept;
    void setUniformArray(const char *name, std::span<const glm::vec4> values) const noexcept;
    void setUniformArray(const char *name, std::span<const glm::mat4> values) const noexcept;

    void bindTexture(int unit, const char *uniformName, GLuint texId, GLenum target = GL_TEXTURE_2D,
                     bool generateMipmap = false) const noexcept;

  private:
    explicit ShaderProgram(GLuint program) noexcept : program(program) {}
    GLuint program = 0;
};

class Texture2D {
  public:
    Texture2D() = default;
    ~Texture2D();

    Texture2D(const Texture2D &) = delete;
    Texture2D &operator=(const Texture2D &) = delete;
    Texture2D(Texture2D &&other) noexcept;
    Texture2D &operator=(Texture2D &&other) noexcept;

    void createRGBA32F(int width, int height, GLint filter = GL_LINEAR_MIPMAP_LINEAR);
    void createDepth32F(int width, int height);
    void createRGB8(int width, int height, const unsigned char *data);
    void generateMipmap() const noexcept;

    [[nodiscard]] GLuint id() const noexcept { return handle; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle != 0; }
    void reset() noexcept;

  private:
    void ensureCreated() noexcept;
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
    void createStorage(GLenum internalFormat, int width, int height, int layers);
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
    void draw(const ShaderProgram &shader) const noexcept;
    void drawTexture(const ShaderProgram &shader, GLuint texture, int width, int height,
                     bool generateMipmap = false) const noexcept;
    void reset() noexcept;

  private:
    GLuint vbo = 0;
    GLuint ibo = 0;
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
    void reset() noexcept;

  private:
    std::array<GLuint, 5> vbos = {};
};

#endif
