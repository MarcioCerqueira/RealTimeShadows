#ifndef IMAGE_H
#define IMAGE_H

#include <filesystem>
#include <vector>

class Image {
  public:
    Image() = default;
    Image(int width, int height, int channels);
    explicit Image(const std::filesystem::path &filename);

    void computeBoundingBoxFromOpenGLImage();

    [[nodiscard]] unsigned char *getData() { return data.data(); }
    [[nodiscard]] const unsigned char *getData() const { return data.data(); }
    [[nodiscard]] int getWidth() const { return width; }
    [[nodiscard]] int getHeight() const { return height; }
    [[nodiscard]] int getXMin() const { return xmin; }
    [[nodiscard]] int getXMax() const { return xmax; }
    [[nodiscard]] int getYMin() const { return ymin; }
    [[nodiscard]] int getYMax() const { return ymax; }

  private:
    std::vector<unsigned char> data;
    int width = 0;
    int height = 0;
    int xmin = 0;
    int xmax = 0;
    int ymin = 0;
    int ymax = 0;
};

#endif
