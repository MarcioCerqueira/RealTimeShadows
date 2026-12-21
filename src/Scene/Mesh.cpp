#include "Scene/Mesh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <utility>
#include "glm/gtc/matrix_transform.hpp"
#include "glm/gtx/transform2.hpp"
#include "IO/OBJLoader.h"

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

glm::vec3 Mesh::computeCentroid() const {
    const size_t numPoints = pointCloud.size() / 3uz;
    if (numPoints == 0uz) {
        return glm::vec3(0.0f);
    }

    const glm::vec3 sum =
        std::ranges::fold_left(std::span{pointCloud}.first(numPoints * 3uz) | std::views::chunk(3), glm::vec3(0.0f),
                               [](const glm::vec3 &acc, auto p) { return acc + glm::vec3(p[0], p[1], p[2]); });

    return sum / static_cast<float>(numPoints);
}

void Mesh::loadOBJFile(const std::filesystem::path &filename) {
    OBJModel model = loadOBJ(filename);

    const size_t numVertices = model.numVertices();
    const size_t numTriangles = model.numTriangles();

    pointCloud = std::move(model.vertices);
    normalVector.assign(pointCloud.size(), 0.0f);
    if (!model.normals.empty()) {
        const size_t copyCount = std::min(pointCloud.size(), model.normals.size());
        std::ranges::copy(std::span{model.normals}.first(copyCount), normalVector.begin());
    }

    indices.clear();
    indices.reserve(numTriangles * 3uz);
    for (const auto &tri : model.triangles) {
        indices.append_range(tri.vIndices);
    }

    // Reserve the 3rd coordinate to select the proper texture for rendering.
    textureCoords.assign(numVertices * 3uz, 0.0f);
    if (!model.texcoords.empty()) {
        const size_t numTexcoords = model.numTexcoords();
        for (const auto &tri : model.triangles) {
            for (const auto &[tIdx, vIdx] : std::views::zip(tri.tIndices, tri.vIndices)) {
                if (tIdx >= 0 && std::cmp_less(tIdx, numTexcoords) && vIdx >= 0 && std::cmp_less(vIdx, numVertices)) {
                    const size_t tcBase = static_cast<size_t>(tIdx) * 2uz;
                    const size_t dstBase = static_cast<size_t>(vIdx) * 3uz;
                    textureCoords[dstBase + 0uz] = model.texcoords[tcBase + 0uz];
                    textureCoords[dstBase + 1uz] = model.texcoords[tcBase + 1uz];
                    textureCoords[dstBase + 2uz] = 0.0f;
                }
            }
        }
    }
}

void Mesh::loadTexture(const std::filesystem::path &filename, int id) {
    textures.clear();
    textures.emplace_back(filename);

    const float texId = static_cast<float>(id);
    for (auto coord : std::span{textureCoords}.first((textureCoords.size() / 3uz) * 3uz) | std::views::chunk(3)) {
        coord[2] = texId;
    }
}

void Mesh::loadColorFromOBJFile(const std::filesystem::path &filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("loadColorFromOBJFile() failed: can't open file \"" + filename.string() + "\".");
    }

    colors.assign(pointCloud.size(), 0.0f);
    const size_t maxVertices = pointCloud.size() / 3;
    size_t numVertices = 0;

    std::string line;
    while (std::getline(file, line) && numVertices < maxVertices) {
        std::istringstream iss(line);
        if (std::string token; !(iss >> token) || token != "v") {
            continue;
        }

        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;
        if (!(iss >> x >> y >> z >> r >> g >> b)) {
            return;
        }

        const size_t base = numVertices * 3;
        colors[base + 0] = r;
        colors[base + 1] = g;
        colors[base + 2] = b;
        numVertices++;
    }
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
    glm::mat4 rotationMatrix = glm::rotate(x, glm::vec3(1.0f, 0.0f, 0.0f));
    rotationMatrix *= glm::rotate(y, glm::vec3(0.0f, 1.0f, 0.0f));
    rotationMatrix *= glm::rotate(z, glm::vec3(0.0f, 0.0f, 1.0f));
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
