#ifndef MESH_H
#define MESH_H

#include <filesystem>
#include <vector>
#include "glm/glm.hpp"
#include "Image.h"

class Mesh {
  public:
    Mesh() = default;
    Mesh(int numberOfPoints, int numberOfTriangles);

    void addObject(const Mesh &mesh);
    void computeNormals();
    [[nodiscard]] glm::vec3 computeCentroid() const;
    void loadOBJFile(const std::filesystem::path &filename);
    void loadTexture(const std::filesystem::path &filename, int id);
    void loadColorFromOBJFile(const std::filesystem::path &filename);
    void translate(float x, float y, float z);
    void scale(float x, float y, float z);
    void rotate(float x, float y, float z);

    void setBaseColor(float r, float g, float b);

    [[nodiscard]] std::vector<float> &getPointCloud() { return pointCloud; }
    [[nodiscard]] const std::vector<float> &getPointCloud() const { return pointCloud; }
    [[nodiscard]] std::vector<float> &getNormalVector() { return normalVector; }
    [[nodiscard]] const std::vector<float> &getNormalVector() const { return normalVector; }
    [[nodiscard]] std::vector<float> &getTextureCoords() { return textureCoords; }
    [[nodiscard]] const std::vector<float> &getTextureCoords() const { return textureCoords; }
    [[nodiscard]] std::vector<float> &getColors() { return colors; }
    [[nodiscard]] const std::vector<float> &getColors() const { return colors; }
    [[nodiscard]] std::vector<int> &getIndices() { return indices; }
    [[nodiscard]] const std::vector<int> &getIndices() const { return indices; }
    [[nodiscard]] const std::vector<Image> &getTextures() const { return textures; }

    [[nodiscard]] int getPointCloudSize() const { return static_cast<int>(pointCloud.size()); }
    [[nodiscard]] int getIndicesSize() const { return static_cast<int>(indices.size()); }
    [[nodiscard]] int getTextureCoordsSize() const { return static_cast<int>(textureCoords.size()); }
    [[nodiscard]] int getColorsSize() const { return static_cast<int>(colors.size()); }
    [[nodiscard]] int getNumberOfTextures() const { return static_cast<int>(textures.size()); }
    [[nodiscard]] int getNumberOfTriangles() const { return static_cast<int>(indices.size() / 3); }
    [[nodiscard]] bool textureFromImage() const { return !textures.empty(); }

  private:
    std::vector<float> pointCloud;
    std::vector<float> normalVector;
    std::vector<float> textureCoords;
    std::vector<float> colors;
    std::vector<int> indices;
    std::vector<Image> textures;
};

#endif
