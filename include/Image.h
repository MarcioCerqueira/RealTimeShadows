#ifndef IMAGE_H
#define IMAGE_H

#include <string>
#include <vector>

class Image {
  public:
    Image() = default;
    Image(int width, int height, int channels);
    explicit Image(const std::string &filename);

    void computeBoundingBoxFromOpenGLImage();

    unsigned char *getData() { return data.data(); }
    const unsigned char *getData() const { return data.data(); }
    int getWidth() const { return width; }
    int getHeight() const { return height; }
    int getXMin() const { return xmin; }
    int getXMax() const { return xmax; }
    int getYMin() const { return ymin; }
    int getYMax() const { return ymax; }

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
