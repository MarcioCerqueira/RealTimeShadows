#include "Filter.h"

#include <cmath>
#include <numbers>
#include <vector>

void Filter::buildGaussianKernel(int order) {
    if (order <= 0) {
        this->order = 0;
        kernel.clear();
        return;
    }

    this->order = order;
    kernel.resize(static_cast<size_t>(order));
    std::vector<int> gaussianWeights(static_cast<size_t>(order));
    const float norm = std::pow(2.0f, static_cast<float>(order - 1));
    int coef = 1;

    // first, we compute the gaussian kernel weights based on the Pascal's triangle
    for (int j = 0; j < order; j++) {
        if (j == 0) {
            coef = 1;
        } else {
            coef = coef * (order - 1 - j + 1) / j;
        }
        gaussianWeights[static_cast<size_t>(j)] = coef;
    }

    // next, we normalize them based on the kernel size
    for (int k = 0; k < order; k++) {
        kernel[static_cast<size_t>(k)] = static_cast<float>(gaussianWeights[static_cast<size_t>(k)]) / norm;
    }
}

void Filter::buildBilateralKernel(int order) {
    if (order <= 0) {
        this->order = 0;
        kernel.clear();
        return;
    }

    this->order = order;
    kernel.assign(static_cast<size_t>(order), 0.0f);
    const int kernelCenter = order / 2;

    constexpr float kInvSqrt2Pi = std::numbers::inv_sqrtpi_v<float> / std::numbers::sqrt2_v<float>;
    for (int i = 0; i <= kernelCenter; i++) {
        const float value =
            kInvSqrt2Pi * std::exp((-0.5f * static_cast<float>(i * i)) / (sigmaSpace * sigmaSpace)) / sigmaSpace;
        kernel[static_cast<size_t>(kernelCenter - i)] = value;
        if (kernelCenter + i < order) {
            kernel[static_cast<size_t>(kernelCenter) + static_cast<size_t>(i)] = value;
        }
    }
}
