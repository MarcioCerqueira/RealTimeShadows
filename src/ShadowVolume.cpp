#include "ShadowVolume.h"

#include <algorithm>
#include <array>
#include <ranges>
#include <span>

namespace {

void writeQuadIndices(std::span<int> indices, int triangle, bool frontFacing) {
    constexpr std::array frontOffsets{1, 0, 3, 1, 3, 4, 2, 1, 4, 2, 4, 5, 0, 2, 5, 0, 5, 3};
    constexpr std::array backOffsets{4, 3, 0, 4, 0, 1, 5, 4, 1, 5, 1, 2, 3, 5, 2, 3, 2, 0};

    const auto &offsets = frontFacing ? frontOffsets : backOffsets;
    const auto dst = indices.subspan(static_cast<size_t>(triangle) * offsets.size(), offsets.size());
    const int vBase = triangle * 6;
    std::ranges::transform(offsets, dst.begin(), [vBase](int offset) { return vBase + offset; });
}

glm::vec3 readVec3(std::span<const float> buffer, size_t vertexIndex) {
    const size_t base = vertexIndex * 3uz;
    return glm::vec3(buffer[base + 0uz], buffer[base + 1uz], buffer[base + 2uz]);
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
        const size_t triBase = static_cast<size_t>(triangle) * 3uz;
        const size_t v0 = static_cast<size_t>(sceneIndices[triBase + 0uz]);
        const size_t v1 = static_cast<size_t>(sceneIndices[triBase + 1uz]);
        const size_t v2 = static_cast<size_t>(sceneIndices[triBase + 2uz]);
        const size_t quadBase = static_cast<size_t>(triangle) * 18uz;

        // define default color for every vertex
        for (size_t vertex = 0uz; vertex < 6uz; vertex++) {
            quadColors[quadBase + vertex * 3uz + 0uz] = 1.0f;
            quadColors[quadBase + vertex * 3uz + 1uz] = 0.0f;
            quadColors[quadBase + vertex * 3uz + 2uz] = 0.0f;
        }

        // define edges
        for (size_t axis = 0uz; axis < 3uz; axis++) {
            quadPoints[quadBase + 0uz * 3uz + axis] = scenePoints[v0 * 3uz + axis];
            quadPoints[quadBase + 1uz * 3uz + axis] = scenePoints[v1 * 3uz + axis];
            quadPoints[quadBase + 2uz * 3uz + axis] = scenePoints[v2 * 3uz + axis];
            quadPoints[quadBase + 3uz * 3uz + axis] = (scenePoints[v0 * 3uz + axis] - lightPosition[axis]) * inf;
            quadPoints[quadBase + 4uz * 3uz + axis] = (scenePoints[v1 * 3uz + axis] - lightPosition[axis]) * inf;
            quadPoints[quadBase + 5uz * 3uz + axis] = (scenePoints[v2 * 3uz + axis] - lightPosition[axis]) * inf;
        }

        // normal per point
        for (size_t vertex = 0uz; vertex < 6uz; vertex++) {
            for (size_t axis = 0uz; axis < 3uz; axis++) {
                quadNormals[quadBase + vertex * 3uz + axis] = quadPoints[quadBase + vertex * 3uz + axis];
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
        const size_t triBase = static_cast<size_t>(triangle) * 3uz;
        const size_t v0 = static_cast<size_t>(sceneIndices[triBase + 0uz]);
        const size_t v1 = static_cast<size_t>(sceneIndices[triBase + 1uz]);
        const size_t v2 = static_cast<size_t>(sceneIndices[triBase + 2uz]);
        const size_t quadBase = static_cast<size_t>(triangle) * 18uz;

        // define edges
        for (size_t axis = 0uz; axis < 3uz; axis++) {
            quadPoints[quadBase + 3uz * 3uz + axis] = (scenePoints[v0 * 3uz + axis] - lightPosition[axis]) * inf;
            quadPoints[quadBase + 4uz * 3uz + axis] = (scenePoints[v1 * 3uz + axis] - lightPosition[axis]) * inf;
            quadPoints[quadBase + 5uz * 3uz + axis] = (scenePoints[v2 * 3uz + axis] - lightPosition[axis]) * inf;
        }

        const glm::vec3 n =
            (readVec3(sceneNormals, v0) + readVec3(sceneNormals, v1) + readVec3(sceneNormals, v2)) / 3.0f;
        writeQuadIndices(quadIndices, triangle, glm::dot(n, lightPosition) >= 0.0f);
    }
}
