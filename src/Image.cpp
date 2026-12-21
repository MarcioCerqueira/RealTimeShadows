#include "Image.h"

#include <stdexcept>
#include <opencv2/opencv.hpp>

Image::Image(int width, int height, int channels)
    : data(static_cast<size_t>(width) * static_cast<size_t>(height) * static_cast<size_t>(channels), 0), width(width),
      height(height) {}

Image::Image(const std::filesystem::path &filename) {
    cv::Mat img = cv::imread(filename.string(), cv::IMREAD_COLOR);
    if (img.empty()) {
        throw std::runtime_error("Failed to load image: " + filename.string());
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

    const auto rowHasRedPixel = [&](int y) {
        for (int x = 0; x < width; x++) {
            if (isRedPixel(x, y)) {
                return true;
            }
        }
        return false;
    };
    const auto columnHasRedPixel = [&](int x) {
        for (int y = 0; y < height; y++) {
            if (isRedPixel(x, y)) {
                return true;
            }
        }
        return false;
    };

    for (int y = 0; y < height; y++) {
        if (rowHasRedPixel(y)) {
            ymin = y;
            break;
        }
    }
    for (int y = height - 1; y > 0; y--) {
        if (rowHasRedPixel(y)) {
            ymax = y;
            break;
        }
    }
    for (int x = 0; x < width; x++) {
        if (columnHasRedPixel(x)) {
            xmin = x;
            break;
        }
    }
    for (int x = width - 1; x > 0; x--) {
        if (columnHasRedPixel(x)) {
            xmax = x;
            break;
        }
    }
}
