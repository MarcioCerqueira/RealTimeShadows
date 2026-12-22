#include "Scene/Mesh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <glm/gtc/matrix_transform.hpp>
#include <tiny_obj_loader.h>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace {

tinyobj::ObjReader parseObjFile(const std::filesystem::path &filename) {
    tinyobj::ObjReaderConfig config;
    config.triangulate = true;
    config.vertex_color = true;

    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(filename.string(), config) || !reader.Error().empty()) {
        throw std::runtime_error(std::format("Failed to load OBJ file \"{}\": {}", filename.string(), reader.Error()));
    }
    return reader;
}

} // namespace

Mesh::Mesh(int numberOfPoints, int numberOfTriangles)
    : pointCloud(static_cast<size_t>(numberOfPoints) * 3, 0.0f),
      normalVector(static_cast<size_t>(numberOfPoints) * 3, 0.0f),
      colors(static_cast<size_t>(numberOfPoints) * 3, 0.0f), indices(static_cast<size_t>(numberOfTriangles) * 3, 0) {}

void Mesh::addObject(const Mesh &mesh) {
    if (&mesh == this) {
        return;
    }

    const int vertexOffset = static_cast<int>(pointCloud.size() / 3uz);
    pointCloud.append_range(mesh.pointCloud);
    normalVector.append_range(mesh.normalVector);
    textureCoords.append_range(mesh.textureCoords);
    colors.append_range(mesh.colors);

    indices.reserve(indices.size() + mesh.indices.size());
    indices.append_range(mesh.indices | std::views::transform([vertexOffset](int idx) { return idx + vertexOffset; }));

    textures.append_range(mesh.textures);
}

void Mesh::computeNormals() {
    if (pointCloud.empty()) {
        normalVector.clear();
        return;
    }

    normalVector.assign(pointCloud.size(), 0.0f);
    const size_t numVertices = pointCloud.size() / 3uz;
    std::vector<int> nbSeen(numVertices, 0);

    for (auto tri : std::span{indices}.first((indices.size() / 3uz) * 3uz) | std::views::chunk(3)) {
        const int a = tri[0];
        const int b = tri[1];
        const int c = tri[2];
        const size_t sa = static_cast<size_t>(a);
        const size_t sb = static_cast<size_t>(b);
        const size_t sc = static_cast<size_t>(c);

        const glm::vec3 pa(pointCloud[sa * 3uz + 0uz], pointCloud[sa * 3uz + 1uz], pointCloud[sa * 3uz + 2uz]);
        const glm::vec3 pb(pointCloud[sb * 3uz + 0uz], pointCloud[sb * 3uz + 1uz], pointCloud[sb * 3uz + 2uz]);
        const glm::vec3 pc(pointCloud[sc * 3uz + 0uz], pointCloud[sc * 3uz + 1uz], pointCloud[sc * 3uz + 2uz]);
        const glm::vec3 normal = glm::normalize(glm::cross(pb - pa, pc - pa));

        for (const std::array vertices{a, b, c}; int curV : vertices) {
            const size_t idx = static_cast<size_t>(curV);
            nbSeen[idx]++;
            if (nbSeen[idx] == 1) {
                normalVector[idx * 3uz + 0uz] = normal.x;
                normalVector[idx * 3uz + 1uz] = normal.y;
                normalVector[idx * 3uz + 2uz] = normal.z;
            } else {
                const float invCount = 1.0f / static_cast<float>(nbSeen[idx]);
                normalVector[idx * 3uz + 0uz] = std::lerp(normalVector[idx * 3uz + 0uz], normal.x, invCount);
                normalVector[idx * 3uz + 1uz] = std::lerp(normalVector[idx * 3uz + 1uz], normal.y, invCount);
                normalVector[idx * 3uz + 2uz] = std::lerp(normalVector[idx * 3uz + 2uz], normal.z, invCount);
            }
        }
    }
}

void Mesh::loadOBJFile(const std::filesystem::path &filename) {
    const tinyobj::ObjReader reader = parseObjFile(filename);
    const auto &attrib = reader.GetAttrib();
    const auto &shapes = reader.GetShapes();

    pointCloud = attrib.vertices;
    const size_t numVertices = pointCloud.size() / 3uz;

    normalVector.assign(pointCloud.size(), 0.0f);
    if (!attrib.normals.empty()) {
        const size_t copyCount = std::min(pointCloud.size(), attrib.normals.size());
        std::ranges::copy(std::span{attrib.normals}.first(copyCount), normalVector.begin());
    }

    size_t totalIndices = 0uz;
    for (const auto &shape : shapes) {
        totalIndices += shape.mesh.indices.size();
    }
    indices.clear();
    indices.reserve(totalIndices);
    for (const auto &shape : shapes) {
        for (const auto &idx : shape.mesh.indices) {
            indices.push_back(idx.vertex_index);
        }
    }

    // Reserve the 3rd coordinate to select the proper texture for rendering.
    textureCoords.assign(numVertices * 3uz, 0.0f);
    if (!attrib.texcoords.empty()) {
        const size_t numTexcoords = attrib.texcoords.size() / 2uz;
        for (const auto &shape : shapes) {
            for (const auto &idx : shape.mesh.indices) {
                const int vIdx = idx.vertex_index;
                const int tIdx = idx.texcoord_index;
                if (tIdx >= 0 && std::cmp_less(tIdx, numTexcoords) && vIdx >= 0 && std::cmp_less(vIdx, numVertices)) {
                    const size_t tcBase = static_cast<size_t>(tIdx) * 2uz;
                    const size_t dstBase = static_cast<size_t>(vIdx) * 3uz;
                    textureCoords[dstBase + 0uz] = attrib.texcoords[tcBase + 0uz];
                    textureCoords[dstBase + 1uz] = attrib.texcoords[tcBase + 1uz];
                    textureCoords[dstBase + 2uz] = 0.0f;
                }
            }
        }
    }

    // Defer copying vertex colors until loadColorFromOBJFile ("cf") is explicitly requested,
    // because tinyobjloader defaults missing vertex colors to {1, 1, 1}.
    loadedObjPath = filename;
    cachedObjColors = attrib.colors;
}

void Mesh::loadTexture(const std::filesystem::path &filename, int id) {
    int width = 0;
    int height = 0;
    int channelsInFile = 0;
    const std::string pathStr = filename.string();
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> pixels(
        stbi_load(pathStr.c_str(), &width, &height, &channelsInFile, 3), &stbi_image_free);
    if (!pixels || width <= 0 || height <= 0) {
        throw std::runtime_error(std::format("Failed to load image: {}", pathStr));
    }

    const size_t byteCount = static_cast<size_t>(width) * static_cast<size_t>(height) * 3uz;
    textures.clear();
    textures.push_back(TextureImage{
        .width = width,
        .height = height,
        .pixels = std::vector<unsigned char>(pixels.get(), pixels.get() + byteCount),
    });

    const float texId = static_cast<float>(id);
    for (auto coord : std::span{textureCoords}.first((textureCoords.size() / 3uz) * 3uz) | std::views::chunk(3)) {
        coord[2] = texId;
    }
}

void Mesh::loadColorFromOBJFile(const std::filesystem::path &filename) {
    if (filename == loadedObjPath && cachedObjColors.size() == pointCloud.size()) {
        colors = cachedObjColors;
        return;
    }

    const tinyobj::ObjReader reader = parseObjFile(filename);
    const auto &srcColors = reader.GetAttrib().colors;
    colors.assign(pointCloud.size(), 0.0f);
    const size_t copyCount = std::min(colors.size(), srcColors.size());
    std::ranges::copy(std::span{srcColors}.first(copyCount), colors.begin());
}

void Mesh::setBaseColor(float r, float g, float b) {
    colors.resize(pointCloud.size());
    for (auto color : std::span{colors}.first((colors.size() / 3uz) * 3uz) | std::views::chunk(3)) {
        color[0] = r;
        color[1] = g;
        color[2] = b;
    }
}

void Mesh::translate(float x, float y, float z) {
    for (auto point : std::span{pointCloud}.first((pointCloud.size() / 3uz) * 3uz) | std::views::chunk(3)) {
        point[0] += x;
        point[1] += y;
        point[2] += z;
    }
}

void Mesh::scale(float x, float y, float z) {
    for (auto point : std::span{pointCloud}.first((pointCloud.size() / 3uz) * 3uz) | std::views::chunk(3)) {
        point[0] *= x;
        point[1] *= y;
        point[2] *= z;
    }
}

void Mesh::rotate(float x, float y, float z) {
    glm::mat4 rotationMatrix(1.0f);
    rotationMatrix = glm::rotate(rotationMatrix, glm::radians(x), glm::vec3(1.0f, 0.0f, 0.0f));
    rotationMatrix = glm::rotate(rotationMatrix, glm::radians(y), glm::vec3(0.0f, 1.0f, 0.0f));
    rotationMatrix = glm::rotate(rotationMatrix, glm::radians(z), glm::vec3(0.0f, 0.0f, 1.0f));
    auto rotateTuple = [rot = glm::mat3(rotationMatrix)](auto vec) {
        const glm::vec3 v = rot * glm::vec3(vec[0], vec[1], vec[2]);
        vec[0] = v.x;
        vec[1] = v.y;
        vec[2] = v.z;
    };

    const size_t alignedSize = (pointCloud.size() / 3uz) * 3uz;
    for (auto point : std::span{pointCloud}.first(alignedSize) | std::views::chunk(3)) {
        rotateTuple(point);
    }
    if (normalVector.size() >= pointCloud.size()) {
        for (auto normal : std::span{normalVector}.first(alignedSize) | std::views::chunk(3)) {
            rotateTuple(normal);
        }
    }
}
