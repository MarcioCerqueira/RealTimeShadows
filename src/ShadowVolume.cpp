#include "ShadowVolume.h"

#include <array>
#include <span>

namespace {

void writeQuadIndices(std::span<int> indices, int triangle, bool frontFacing) {
    constexpr std::array frontOffsets{1, 0, 3, 1, 3, 4, 2, 1, 4, 2, 4, 5, 0, 2, 5, 0, 5, 3};
    constexpr std::array backOffsets{4, 3, 0, 4, 0, 1, 5, 4, 1, 5, 1, 2, 3, 5, 2, 3, 2, 0};

    const auto &offsets = frontFacing ? frontOffsets : backOffsets;
    const size_t base = static_cast<size_t>(triangle) * offsets.size();
    const int vBase = triangle * 6;
    for (size_t i = 0; i < offsets.size(); i++) {
        indices[base + i] = vBase + offsets[i];
    }
}

glm::vec3 readVec3(std::span<const float> buffer, size_t vertexIndex) {
    const size_t base = vertexIndex * 3;
    return glm::vec3(buffer[base + 0], buffer[base + 1], buffer[base + 2]);
}

} // namespace

ShadowVolume::ShadowVolume(int infinity) : infinity(infinity) {}

void ShadowVolume::build(const Mesh &scene, const glm::vec3 &lightPosition) {
    const int numTriangles = scene.getNumberOfTriangles();
    quads = Mesh(numTriangles * 6, numTriangles * 6);

    const auto &scenePoints = scene.getPointCloud();
    const auto &sceneNormals = scene.getNormalVector();
    const auto &sceneIndices = scene.getIndices();

    auto &quadPoints = quads.getPointCloud();
    auto &quadNormals = quads.getNormalVector();
    auto &quadColors = quads.getColors();
    auto &quadIndices = quads.getIndices();

    const float inf = static_cast<float>(infinity);

    for (int triangle = 0; triangle < numTriangles; triangle++) {
        const size_t triBase = static_cast<size_t>(triangle) * 3;
        const size_t v0 = static_cast<size_t>(sceneIndices[triBase + 0]);
        const size_t v1 = static_cast<size_t>(sceneIndices[triBase + 1]);
        const size_t v2 = static_cast<size_t>(sceneIndices[triBase + 2]);
        const size_t quadBase = static_cast<size_t>(triangle) * 18;

        // define default color for every vertex
        for (size_t vertex = 0; vertex < 6; vertex++) {
            quadColors[quadBase + vertex * 3 + 0] = 1.0f;
            quadColors[quadBase + vertex * 3 + 1] = 0.0f;
            quadColors[quadBase + vertex * 3 + 2] = 0.0f;
        }

        // define edges
        for (size_t axis = 0; axis < 3; axis++) {
            quadPoints[quadBase + 0 * 3 + axis] = scenePoints[v0 * 3 + axis];
            quadPoints[quadBase + 1 * 3 + axis] = scenePoints[v1 * 3 + axis];
            quadPoints[quadBase + 2 * 3 + axis] = scenePoints[v2 * 3 + axis];
            quadPoints[quadBase + 3 * 3 + axis] = (scenePoints[v0 * 3 + axis] - lightPosition[axis]) * inf;
            quadPoints[quadBase + 4 * 3 + axis] = (scenePoints[v1 * 3 + axis] - lightPosition[axis]) * inf;
            quadPoints[quadBase + 5 * 3 + axis] = (scenePoints[v2 * 3 + axis] - lightPosition[axis]) * inf;
        }

        // normal per point
        for (size_t vertex = 0; vertex < 6; vertex++) {
            for (size_t axis = 0; axis < 3; axis++) {
                quadNormals[quadBase + vertex * 3 + axis] = quadPoints[quadBase + vertex * 3 + axis];
            }
        }

        const glm::vec3 n =
            (readVec3(sceneNormals, v0) + readVec3(sceneNormals, v1) + readVec3(sceneNormals, v2)) / 3.0f;
        writeQuadIndices(quadIndices, triangle, glm::dot(n, lightPosition) >= 0.0f);
    }
}

void ShadowVolume::update(const Mesh &scene, const glm::vec3 &lightPosition) {
    const int numTriangles = scene.getNumberOfTriangles();
    const auto &scenePoints = scene.getPointCloud();
    const auto &sceneNormals = scene.getNormalVector();
    const auto &sceneIndices = scene.getIndices();

    auto &quadPoints = quads.getPointCloud();
    auto &quadIndices = quads.getIndices();

    const float inf = static_cast<float>(infinity);

    for (int triangle = 0; triangle < numTriangles; triangle++) {
        const size_t triBase = static_cast<size_t>(triangle) * 3;
        const size_t v0 = static_cast<size_t>(sceneIndices[triBase + 0]);
        const size_t v1 = static_cast<size_t>(sceneIndices[triBase + 1]);
        const size_t v2 = static_cast<size_t>(sceneIndices[triBase + 2]);
        const size_t quadBase = static_cast<size_t>(triangle) * 18;

        // define edges
        for (size_t axis = 0; axis < 3; axis++) {
            quadPoints[quadBase + 3 * 3 + axis] = (scenePoints[v0 * 3 + axis] - lightPosition[axis]) * inf;
            quadPoints[quadBase + 4 * 3 + axis] = (scenePoints[v1 * 3 + axis] - lightPosition[axis]) * inf;
            quadPoints[quadBase + 5 * 3 + axis] = (scenePoints[v2 * 3 + axis] - lightPosition[axis]) * inf;
        }

        const glm::vec3 n =
            (readVec3(sceneNormals, v0) + readVec3(sceneNormals, v1) + readVec3(sceneNormals, v2)) / 3.0f;
        writeQuadIndices(quadIndices, triangle, glm::dot(n, lightPosition) >= 0.0f);
    }
}
