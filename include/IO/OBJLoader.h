#ifndef OBJLOADER_H
#define OBJLOADER_H

#include <array>
#include <cstddef>
#include <filesystem>
#include <vector>

struct OBJTriangle {
    std::array<int, 3> vIndices{-1, -1, -1};
    std::array<int, 3> tIndices{-1, -1, -1};
    std::array<int, 3> nIndices{-1, -1, -1};
};

struct OBJModel {
    std::filesystem::path pathname;
    std::vector<float> vertices;  // 3 floats per vertex (0-based)
    std::vector<float> normals;   // 3 floats per normal (0-based)
    std::vector<float> texcoords; // 2 floats per texcoord (0-based)
    std::vector<OBJTriangle> triangles;

    [[nodiscard]] std::size_t numVertices() const { return vertices.size() / 3; }
    [[nodiscard]] std::size_t numNormals() const { return normals.size() / 3; }
    [[nodiscard]] std::size_t numTexcoords() const { return texcoords.size() / 2; }
    [[nodiscard]] std::size_t numTriangles() const { return triangles.size(); }
};

[[nodiscard]] OBJModel loadOBJ(const std::filesystem::path &filename);

#endif
