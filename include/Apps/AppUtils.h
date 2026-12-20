#ifndef APP_UTILS_H
#define APP_UTILS_H

#include <cstdint>
#include <string>

struct AppOptions {
    std::string configFile;
    std::string outputImagePath;
    std::string technique;
    int benchmarkFrames = 5;
    int width = 0;
    int height = 0;
    bool offscreen = false;
};

struct OffscreenTarget {
    unsigned int fbo = 0;
    unsigned int colorTexture = 0;
    unsigned int depthStencilRbo = 0;
    int width = 0;
    int height = 0;
};

enum class FrameCaptureResult : std::uint8_t { Continue, Captured, Failed };

bool equalsIgnoreCase(const std::string &a, const std::string &b);
bool parseAppArguments(int argc, char **argv, AppOptions &options);
bool createOffscreenTarget(int width, int height, OffscreenTarget &target);
void destroyOffscreenTarget(OffscreenTarget &target);
void beginFrameTiming(const AppOptions &options);
FrameCaptureResult endFrameAndMaybeCapture(const AppOptions &options, int windowWidth, int windowHeight,
                                           unsigned int readFBO = 0);
void calculateFPS(int &frameCount, int &currentTime, int &previousTime, float &fps);

#endif
