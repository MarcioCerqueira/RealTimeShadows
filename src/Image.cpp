#include "Image.h"

#include <stdexcept>
#include <opencv2/opencv.hpp>

Image::Image(int width, int height, int channels)
    : data(static_cast<size_t>(width) * static_cast<size_t>(height) * static_cast<size_t>(channels), 0), width(width),
      height(height) {}

Image::Image(const std::string &filename) {
    cv::Mat img = cv::imread(filename, cv::IMREAD_COLOR);
    if (img.empty()) {
        throw std::runtime_error("Failed to load image: " + filename);
    }

#if defined(CV_MAJOR_VERSION) && CV_MAJOR_VERSION < 3
    cv::cvtColor(img, img, CV_BGR2RGB);
#else
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
#endif
    if (!img.isContinuous()) {
        img = img.clone();
    }

    width = img.cols;
    height = img.rows;
    const size_t byteCount = img.total() * img.elemSize();
    data.assign(img.data, img.data + byteCount);
}

void Image::computeBoundingBoxFromOpenGLImage() {
    if (width <= 0 || height <= 0 || data.size() < static_cast<size_t>(width) * static_cast<size_t>(height) * 3) {
        return;
    }

    auto isRedPixel = [this](int x, int y) {
        const int row = height - 1 - y;
        const size_t base = (static_cast<size_t>(row) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3;
        return static_cast<int>(data[base + 0]) == 255 && static_cast<int>(data[base + 1]) == 0 &&
               static_cast<int>(data[base + 2]) == 0;
    };

    bool doBreak = false;
    for (int y = 0; !doBreak && y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (isRedPixel(x, y)) {
                ymin = y;
                doBreak = true;
                break;
            }
        }
    }

    doBreak = false;
    for (int y = height - 1; !doBreak && y > 0; y--) {
        for (int x = 0; x < width; x++) {
            if (isRedPixel(x, y)) {
                ymax = y;
                doBreak = true;
                break;
            }
        }
    }

    doBreak = false;
    for (int x = 0; !doBreak && x < width; x++) {
        for (int y = 0; y < height; y++) {
            if (isRedPixel(x, y)) {
                xmin = x;
                doBreak = true;
                break;
            }
        }
    }

    doBreak = false;
    for (int x = width - 1; !doBreak && x > 0; x--) {
        for (int y = 0; y < height; y++) {
            if (isRedPixel(x, y)) {
                xmax = x;
                doBreak = true;
                break;
            }
        }
    }
}
