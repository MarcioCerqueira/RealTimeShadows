#ifndef OBJLOADER_H
#define OBJLOADER_H

#include <array>
#include <cstddef>
#include <string>
#include <vector>

struct OBJTriangle {
    std::array<int, 3> vIndices = {{-1, -1, -1}};
    std::array<int, 3> tIndices = {{-1, -1, -1}};
    std::array<int, 3> nIndices = {{-1, -1, -1}};
};

struct OBJModel {
    std::string pathname;
    std::vector<float> vertices;  // 3 floats per vertex (0-based)
    std::vector<float> normals;   // 3 floats per normal (0-based)
    std::vector<float> texcoords; // 2 floats per texcoord (0-based)
    std::vector<OBJTriangle> triangles;

    std::size_t numVertices() const { return vertices.size() / 3; }
    std::size_t numNormals() const { return normals.size() / 3; }
    std::size_t numTexcoords() const { return texcoords.size() / 2; }
    std::size_t numTriangles() const { return triangles.size(); }
};

OBJModel loadOBJ(const std::string &filename);

#endif
