#ifndef FILTER_H
#define FILTER_H

#include <span>
#include <vector>

class Filter {
  public:
    void buildGaussianKernel(int order);
    void buildBilateralKernel(int order);

    [[nodiscard]] int getOrder() const { return order; }
    [[nodiscard]] std::span<const float> getKernel() const noexcept { return kernel; }
    [[nodiscard]] float getSigmaSpace() const { return sigmaSpace; }
    [[nodiscard]] float getSigmaColor() const { return sigmaColor; }
    [[nodiscard]] int getIterations() const { return iterations; }

    void setSigmaSpace(float sigmaSpace) { this->sigmaSpace = sigmaSpace; }
    void setSigmaColor(float sigmaColor) { this->sigmaColor = sigmaColor; }
    void setIterations(int iterations) { this->iterations = iterations; }

  private:
    int order = 0;
    std::vector<float> kernel;
    float sigmaSpace = 0.0f;
    float sigmaColor = 0.0f;
    int iterations = 0;
};

#endif
