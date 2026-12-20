#include "Scene/Mesh.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <sstream>
#include <stdexcept>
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

    const int vertexOffset = static_cast<int>(pointCloud.size() / 3);

    pointCloud.insert(pointCloud.end(), mesh.pointCloud.begin(), mesh.pointCloud.end());
    normalVector.insert(normalVector.end(), mesh.normalVector.begin(), mesh.normalVector.end());
    textureCoords.insert(textureCoords.end(), mesh.textureCoords.begin(), mesh.textureCoords.end());
    colors.insert(colors.end(), mesh.colors.begin(), mesh.colors.end());

    indices.reserve(indices.size() + mesh.indices.size());
    for (int idx : mesh.indices) {
        indices.push_back(idx + vertexOffset);
    }

    textures.insert(textures.end(), mesh.textures.begin(), mesh.textures.end());
}

void Mesh::computeNormals() {
    if (pointCloud.empty()) {
        normalVector.clear();
        return;
    }

    normalVector.assign(pointCloud.size(), 0.0f);
    const size_t numVertices = pointCloud.size() / 3;
    std::vector<int> nbSeen(numVertices, 0);

    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        const int a = indices[i + 0];
        const int b = indices[i + 1];
        const int c = indices[i + 2];
        const size_t sa = static_cast<size_t>(a);
        const size_t sb = static_cast<size_t>(b);
        const size_t sc = static_cast<size_t>(c);

        const glm::vec3 pa(pointCloud[sa * 3 + 0], pointCloud[sa * 3 + 1], pointCloud[sa * 3 + 2]);
        const glm::vec3 pb(pointCloud[sb * 3 + 0], pointCloud[sb * 3 + 1], pointCloud[sb * 3 + 2]);
        const glm::vec3 pc(pointCloud[sc * 3 + 0], pointCloud[sc * 3 + 1], pointCloud[sc * 3 + 2]);
        const glm::vec3 normal = glm::normalize(glm::cross(pb - pa, pc - pa));

        const std::array<int, 3> v = {{a, b, c}};
        for (int curV : v) {
            const size_t idx = static_cast<size_t>(curV);
            nbSeen[idx]++;
            if (nbSeen[idx] == 1) {
                normalVector[idx * 3 + 0] = normal.x;
                normalVector[idx * 3 + 1] = normal.y;
                normalVector[idx * 3 + 2] = normal.z;
            } else {
                const float invCount = 1.0f / static_cast<float>(nbSeen[idx]);
                const float prevWeight = 1.0f - invCount;
                normalVector[idx * 3 + 0] = normalVector[idx * 3 + 0] * prevWeight + normal.x * invCount;
                normalVector[idx * 3 + 1] = normalVector[idx * 3 + 1] * prevWeight + normal.y * invCount;
                normalVector[idx * 3 + 2] = normalVector[idx * 3 + 2] * prevWeight + normal.z * invCount;
            }
        }
    }
}

glm::vec3 Mesh::computeCentroid() const {
    glm::vec3 centroid(0.0f);
    const size_t numPoints = pointCloud.size() / 3;
    if (numPoints == 0) {
        return centroid;
    }

    for (size_t point = 0; point < numPoints; point++) {
        centroid.x += pointCloud[point * 3 + 0];
        centroid.y += pointCloud[point * 3 + 1];
        centroid.z += pointCloud[point * 3 + 2];
    }

    return centroid / static_cast<float>(numPoints);
}

void Mesh::loadOBJFile(const std::string &filename) {
    OBJModel model = loadOBJ(filename);

    const size_t numVertices = model.numVertices();
    const size_t numTriangles = model.numTriangles();

    pointCloud = std::move(model.vertices);
    normalVector.assign(pointCloud.size(), 0.0f);
    if (!model.normals.empty()) {
        const size_t copyCount = std::min(pointCloud.size(), model.normals.size());
        std::copy_n(model.normals.begin(), copyCount, normalVector.begin());
    }

    indices.resize(numTriangles * 3);
    for (size_t t = 0; t < numTriangles; t++) {
        indices[t * 3 + 0] = model.triangles[t].vIndices[0];
        indices[t * 3 + 1] = model.triangles[t].vIndices[1];
        indices[t * 3 + 2] = model.triangles[t].vIndices[2];
    }

    // Reserve the 3rd coordinate to select the proper texture for rendering.
    textureCoords.assign(numVertices * 3, 0.0f);
    if (!model.texcoords.empty()) {
        const size_t numTexcoords = model.numTexcoords();
        for (const auto &tri : model.triangles) {
            for (size_t k = 0; k < 3; k++) {
                const int tIdx = tri.tIndices[k];
                const int vIdx = tri.vIndices[k];
                if (tIdx >= 0 && static_cast<size_t>(tIdx) < numTexcoords && vIdx >= 0 &&
                    static_cast<size_t>(vIdx) < numVertices) {
                    const size_t tcBase = static_cast<size_t>(tIdx) * 2;
                    const size_t dstBase = static_cast<size_t>(vIdx) * 3;
                    textureCoords[dstBase + 0] = model.texcoords[tcBase + 0];
                    textureCoords[dstBase + 1] = model.texcoords[tcBase + 1];
                    textureCoords[dstBase + 2] = 0.0f;
                }
            }
        }
    }
}

void Mesh::loadTexture(const std::string &filename, int id) {
    textures.clear();
    textures.emplace_back(filename);

    const float texId = static_cast<float>(id);
    for (size_t coord = 0; coord + 2 < textureCoords.size(); coord += 3) {
        textureCoords[coord + 2] = texId;
    }
}

void Mesh::loadColorFromOBJFile(const std::string &filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("loadColorFromOBJFile() failed: can't open file \"" + filename + "\".");
    }

    colors.assign(pointCloud.size(), 0.0f);
    const size_t maxVertices = pointCloud.size() / 3;
    size_t numVertices = 0;

    std::string line;
    while (std::getline(file, line) && numVertices < maxVertices) {
        std::istringstream iss(line);
        std::string token;
        if (!(iss >> token) || token != "v") {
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
    for (size_t color = 0; color + 2 < colors.size(); color += 3) {
        colors[color + 0] = r;
        colors[color + 1] = g;
        colors[color + 2] = b;
    }
}

void Mesh::translate(float x, float y, float z) {
    for (size_t point = 0; point + 2 < pointCloud.size(); point += 3) {
        pointCloud[point + 0] += x;
        pointCloud[point + 1] += y;
        pointCloud[point + 2] += z;
    }
}

void Mesh::scale(float x, float y, float z) {
    for (size_t point = 0; point + 2 < pointCloud.size(); point += 3) {
        pointCloud[point + 0] *= x;
        pointCloud[point + 1] *= y;
        pointCloud[point + 2] *= z;
    }
}

void Mesh::rotate(float x, float y, float z) {
    glm::mat4 rotationMatrix = glm::rotate(x, glm::vec3(1.0f, 0.0f, 0.0f));
    rotationMatrix *= glm::rotate(y, glm::vec3(0.0f, 1.0f, 0.0f));
    rotationMatrix *= glm::rotate(z, glm::vec3(0.0f, 0.0f, 1.0f));
    const glm::mat3 rot(rotationMatrix);

    const bool hasNormals = normalVector.size() >= pointCloud.size();
    for (size_t point = 0; point + 2 < pointCloud.size(); point += 3) {
        const glm::vec3 p = rot * glm::vec3(pointCloud[point + 0], pointCloud[point + 1], pointCloud[point + 2]);
        pointCloud[point + 0] = p.x;
        pointCloud[point + 1] = p.y;
        pointCloud[point + 2] = p.z;

        if (hasNormals) {
            const glm::vec3 n =
                rot * glm::vec3(normalVector[point + 0], normalVector[point + 1], normalVector[point + 2]);
            normalVector[point + 0] = n.x;
            normalVector[point + 1] = n.y;
            normalVector[point + 2] = n.z;
        }
    }
}
