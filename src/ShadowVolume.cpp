#include "ShadowVolume.h"

namespace {

void writeQuadIndices(std::vector<int> &indices, int triangle, bool frontFacing) {
    const size_t base = static_cast<size_t>(triangle) * 18;
    const int vBase = triangle * 6;

    if (frontFacing) {
        indices[base + 0] = vBase + 1;
        indices[base + 1] = vBase + 0;
        indices[base + 2] = vBase + 3;
        indices[base + 3] = vBase + 1;
        indices[base + 4] = vBase + 3;
        indices[base + 5] = vBase + 4;

        indices[base + 6] = vBase + 2;
        indices[base + 7] = vBase + 1;
        indices[base + 8] = vBase + 4;
        indices[base + 9] = vBase + 2;
        indices[base + 10] = vBase + 4;
        indices[base + 11] = vBase + 5;

        indices[base + 12] = vBase + 0;
        indices[base + 13] = vBase + 2;
        indices[base + 14] = vBase + 5;
        indices[base + 15] = vBase + 0;
        indices[base + 16] = vBase + 5;
        indices[base + 17] = vBase + 3;
    } else {
        indices[base + 0] = vBase + 4;
        indices[base + 1] = vBase + 3;
        indices[base + 2] = vBase + 0;
        indices[base + 3] = vBase + 4;
        indices[base + 4] = vBase + 0;
        indices[base + 5] = vBase + 1;

        indices[base + 6] = vBase + 5;
        indices[base + 7] = vBase + 4;
        indices[base + 8] = vBase + 1;
        indices[base + 9] = vBase + 5;
        indices[base + 10] = vBase + 1;
        indices[base + 11] = vBase + 2;

        indices[base + 12] = vBase + 3;
        indices[base + 13] = vBase + 5;
        indices[base + 14] = vBase + 2;
        indices[base + 15] = vBase + 3;
        indices[base + 16] = vBase + 2;
        indices[base + 17] = vBase + 0;
    }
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

        const glm::vec3 nx0(sceneNormals[v0 * 3 + 0], sceneNormals[v0 * 3 + 1], sceneNormals[v0 * 3 + 2]);
        const glm::vec3 nx1(sceneNormals[v1 * 3 + 0], sceneNormals[v1 * 3 + 1], sceneNormals[v1 * 3 + 2]);
        const glm::vec3 nx2(sceneNormals[v2 * 3 + 0], sceneNormals[v2 * 3 + 1], sceneNormals[v2 * 3 + 2]);
        const glm::vec3 n = (nx0 + nx1 + nx2) / 3.0f;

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

        const glm::vec3 nx0(sceneNormals[v0 * 3 + 0], sceneNormals[v0 * 3 + 1], sceneNormals[v0 * 3 + 2]);
        const glm::vec3 nx1(sceneNormals[v1 * 3 + 0], sceneNormals[v1 * 3 + 1], sceneNormals[v1 * 3 + 2]);
        const glm::vec3 nx2(sceneNormals[v2 * 3 + 0], sceneNormals[v2 * 3 + 1], sceneNormals[v2 * 3 + 2]);
        const glm::vec3 n = (nx0 + nx1 + nx2) / 3.0f;

        writeQuadIndices(quadIndices, triangle, glm::dot(n, lightPosition) >= 0.0f);
    }
}
