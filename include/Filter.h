#ifndef FILTER_H
#define FILTER_H

#include <vector>

class Filter {
  public:
    void buildGaussianKernel(int order);
    void buildBilateralKernel(int order);

    int getOrder() const { return order; }
    const std::vector<float> &getKernel() const { return kernel; }
    float getSigmaSpace() const { return sigmaSpace; }
    float getSigmaColor() const { return sigmaColor; }
    int getIterations() const { return iterations; }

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
