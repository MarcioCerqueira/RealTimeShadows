#ifndef APP_UTILS_H
#define APP_UTILS_H

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

struct AppOptions {
    std::filesystem::path configFile;
    std::filesystem::path outputImagePath;
    std::string technique;
    int warmupFrames = 5;
    int benchmarkFrames = 20;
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

[[nodiscard]] bool equalsIgnoreCase(std::string_view a, std::string_view b);
[[nodiscard]] std::expected<AppOptions, std::string> parseAppArguments(std::span<char *const> args);
[[nodiscard]] std::expected<OffscreenTarget, std::string> createOffscreenTarget(int width, int height);
void destroyOffscreenTarget(OffscreenTarget &target);
void beginFrameTiming(const AppOptions &options);
void recordFramePreprocessMs(double ms) noexcept;
void beginShadowPrepGpuTiming() noexcept;
void endShadowPrepGpuTiming() noexcept;
void finishFrameClock(const AppOptions &options) noexcept;
void cleanupFrameTiming() noexcept;
[[nodiscard]] FrameCaptureResult endFrameAndMaybeCapture(const AppOptions &options, int windowWidth, int windowHeight,
                                                         unsigned int readFBO = 0);
void calculateFPS(int &frameCount, int &currentTime, int &previousTime, float &fps);

#endif
