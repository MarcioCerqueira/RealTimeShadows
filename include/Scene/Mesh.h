#ifndef MESH_H
#define MESH_H

#include <string>
#include <vector>
#include "glm/glm.hpp"
#include "Image.h"

class Mesh {
  public:
    Mesh() = default;
    Mesh(int numberOfPoints, int numberOfTriangles);

    void addObject(const Mesh &mesh);
    void computeNormals();
    glm::vec3 computeCentroid() const;
    void loadOBJFile(const std::string &filename);
    void loadTexture(const std::string &filename, int id);
    void loadColorFromOBJFile(const std::string &filename);
    void translate(float x, float y, float z);
    void scale(float x, float y, float z);
    void rotate(float x, float y, float z);

    void setBaseColor(float r, float g, float b);

    std::vector<float> &getPointCloud() { return pointCloud; }
    const std::vector<float> &getPointCloud() const { return pointCloud; }
    std::vector<float> &getNormalVector() { return normalVector; }
    const std::vector<float> &getNormalVector() const { return normalVector; }
    std::vector<float> &getTextureCoords() { return textureCoords; }
    const std::vector<float> &getTextureCoords() const { return textureCoords; }
    std::vector<float> &getColors() { return colors; }
    const std::vector<float> &getColors() const { return colors; }
    std::vector<int> &getIndices() { return indices; }
    const std::vector<int> &getIndices() const { return indices; }
    const std::vector<Image> &getTextures() const { return textures; }

    int getPointCloudSize() const { return static_cast<int>(pointCloud.size()); }
    int getIndicesSize() const { return static_cast<int>(indices.size()); }
    int getTextureCoordsSize() const { return static_cast<int>(textureCoords.size()); }
    int getColorsSize() const { return static_cast<int>(colors.size()); }
    int getNumberOfTextures() const { return static_cast<int>(textures.size()); }
    int getNumberOfTriangles() const { return static_cast<int>(indices.size() / 3); }
    bool textureFromImage() const { return !textures.empty(); }

  private:
    std::vector<float> pointCloud;
    std::vector<float> normalVector;
    std::vector<float> textureCoords;
    std::vector<float> colors;
    std::vector<int> indices;
    std::vector<Image> textures;
};

#endif
