#include "Image.h"

#include <algorithm>
#include <format>
#include <mdspan>
#include <ranges>
#include <stdexcept>
#include <opencv2/opencv.hpp>

Image::Image(int width, int height, int channels)
    : data(static_cast<size_t>(width) * static_cast<size_t>(height) * static_cast<size_t>(channels), 0), width(width),
      height(height) {}

Image::Image(const std::filesystem::path &filename) {
    cv::Mat img = cv::imread(filename.string(), cv::IMREAD_COLOR);
    if (img.empty()) {
        throw std::runtime_error(std::format("Failed to load image: {}", filename.string()));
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

    const std::mdspan<const unsigned char, std::dextents<size_t, 3>> pixels(data.data(), static_cast<size_t>(height),
                                                                            static_cast<size_t>(width), 3uz);
    auto isRedPixel = [this, pixels](int x, int y) {
        const auto row = static_cast<size_t>(height - 1 - y);
        const auto col = static_cast<size_t>(x);
        return pixels[row, col, 0uz] == 255 && pixels[row, col, 1uz] == 0 && pixels[row, col, 2uz] == 0;
    };

    const auto rows = std::views::iota(0, height);
    const auto cols = std::views::iota(0, width);
    const auto rowHasRedPixel = [&](int y) {
        return std::ranges::any_of(cols, [&](int x) { return isRedPixel(x, y); });
    };
    const auto columnHasRedPixel = [&](int x) {
        return std::ranges::any_of(rows, [&](int y) { return isRedPixel(x, y); });
    };

    if (const auto it = std::ranges::find_if(rows, rowHasRedPixel); it != rows.end()) {
        ymin = *it;
    }
    if (const auto found = std::ranges::find_last_if(std::views::iota(1, height), rowHasRedPixel); !found.empty()) {
        ymax = found.front();
    }
    if (const auto it = std::ranges::find_if(cols, columnHasRedPixel); it != cols.end()) {
        xmin = *it;
    }
    if (const auto found = std::ranges::find_last_if(std::views::iota(1, width), columnHasRedPixel); !found.empty()) {
        xmax = found.front();
    }
}
