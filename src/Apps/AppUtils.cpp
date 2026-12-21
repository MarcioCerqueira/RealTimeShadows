#include "Apps/AppUtils.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <numeric>
#include <optional>
#include <print>
#include <ranges>
#include <string>
#include <system_error>
#include <utility>
#include <vector>
#include <GL/glew.h>
#include <GL/glut.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace {

int g_renderedFrames = 0;
bool g_timingActive = false;
std::chrono::steady_clock::time_point g_frameStartTime;
std::vector<double> g_frameTimesMs;

std::string formatUsage(std::string_view progName) {
    return std::format(
        "Usage: {} <scene_config_file> [--output <image_path>] [--technique <name>] [--frames <N>] [--width <W>] "
        "[--height <H>] [--offscreen]\nExample: {} Configs/Armadillo.txt",
        progName, progName);
}

std::optional<int> parsePositiveInt(std::string_view text) {
    int value = 0;
    const char *const end = text.data() + text.size();
    if (const auto [ptr, ec] =
            std::from_chars(text.data(), end, value); // NOLINT(bugprone-suspicious-stringview-data-usage)
        ec == std::errc{} && ptr == end && value >= 1) {
        return value;
    }
    return std::nullopt;
}

} // namespace

bool equalsIgnoreCase(std::string_view a, std::string_view b) {
    return std::ranges::equal(a, b, [](char ca, char cb) static {
        return std::tolower(static_cast<unsigned char>(ca)) == std::tolower(static_cast<unsigned char>(cb));
    });
}

std::expected<AppOptions, std::string> parseAppArguments(std::span<char *const> args) {
    using namespace std::string_view_literals;
    if (args.size() < 2uz) {
        return std::unexpected(formatUsage(!args.empty() ? std::string_view(args[0]) : "RealTimeShadows"sv));
    }

    const std::string_view progName = args[0];
    AppOptions options;
    options.configFile = args[1];
    for (size_t i = 2uz; i < args.size(); i++) {
        const std::string_view arg = args[i];
        const auto parseIntOption = [&](std::string_view flag, int &target) -> std::expected<void, std::string> {
            const std::string_view val = args[++i];
            if (const auto parsed = parsePositiveInt(val); parsed) {
                target = *parsed;
                return {};
            }
            return std::unexpected(
                std::format("ERROR: {} must be a positive integer (got \"{}\")\n{}", flag, val, formatUsage(progName)));
        };

        if (arg == "--output" && i + 1uz < args.size()) {
            options.outputImagePath = args[++i];
        } else if (arg == "--technique" && i + 1uz < args.size()) {
            options.technique = args[++i];
        } else if (arg == "--frames" && i + 1uz < args.size()) {
            if (auto res = parseIntOption("--frames", options.benchmarkFrames); !res) {
                return std::unexpected(std::move(res.error()));
            }
        } else if (arg == "--width" && i + 1uz < args.size()) {
            if (auto res = parseIntOption("--width", options.width); !res) {
                return std::unexpected(std::move(res.error()));
            }
        } else if (arg == "--height" && i + 1uz < args.size()) {
            if (auto res = parseIntOption("--height", options.height); !res) {
                return std::unexpected(std::move(res.error()));
            }
        } else if (arg == "--offscreen") {
            options.offscreen = true;
        } else {
            return std::unexpected(std::format("Unknown or incomplete option: {}\n{}", arg, formatUsage(progName)));
        }
    }

    if (options.offscreen && options.outputImagePath.empty()) {
        return std::unexpected(
            std::format("ERROR: --offscreen requires --output <image_path>\n{}", formatUsage(progName)));
    }

    return options;
}

std::expected<OffscreenTarget, std::string> createOffscreenTarget(int width, int height) {
    if (width < 1 || height < 1) {
        return std::unexpected(std::format("ERROR: Invalid offscreen target dimensions ({}x{})", width, height));
    }

    GLuint fbo = 0;
    GLuint colorTex = 0;
    GLuint depthStencilRbo = 0;

    glGenFramebuffers(1, &fbo);
    glGenTextures(1, &colorTex);
    glGenRenderbuffers(1, &depthStencilRbo);

    glBindTexture(GL_TEXTURE_2D, colorTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);

    glBindRenderbuffer(GL_RENDERBUFFER, depthStencilRbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, width, height);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colorTex, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depthStencilRbo);

    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    OffscreenTarget target{
        .fbo = fbo, .colorTexture = colorTex, .depthStencilRbo = depthStencilRbo, .width = width, .height = height};

    if (status != GL_FRAMEBUFFER_COMPLETE) {
        destroyOffscreenTarget(target);
        return std::unexpected(
            std::format("ERROR: Offscreen framebuffer incomplete (status=0x{:x}) for {}x{}", status, width, height));
    }

    return target;
}

void destroyOffscreenTarget(OffscreenTarget &target) {
    const OffscreenTarget released = std::exchange(target, OffscreenTarget{});
    if (released.fbo != 0) {
        glDeleteFramebuffers(1, &released.fbo);
    }
    if (released.colorTexture != 0) {
        glDeleteTextures(1, &released.colorTexture);
    }
    if (released.depthStencilRbo != 0) {
        glDeleteRenderbuffers(1, &released.depthStencilRbo);
    }
}

void beginFrameTiming(const AppOptions &options) {
    if (options.outputImagePath.empty()) {
        return;
    }

    if (g_renderedFrames >= 1) {
        g_frameStartTime = std::chrono::steady_clock::now();
        g_timingActive = true;
    } else {
        g_timingActive = false;
    }
}

FrameCaptureResult endFrameAndMaybeCapture(const AppOptions &options, int windowWidth, int windowHeight,
                                           unsigned int readFBO) {
    if (options.outputImagePath.empty()) {
        return FrameCaptureResult::Continue;
    }

    glFinish();

    if (g_renderedFrames == 0) {
        g_renderedFrames++;
        g_timingActive = false;
        return FrameCaptureResult::Continue;
    }

    if (std::exchange(g_timingActive, false)) {
        const auto frameEndTime = std::chrono::steady_clock::now();
        const double elapsedMs = std::chrono::duration<double, std::milli>(frameEndTime - g_frameStartTime).count();
        g_frameTimesMs.push_back(elapsedMs);
    }

    g_renderedFrames++;
    if (std::cmp_less(g_frameTimesMs.size(), options.benchmarkFrames)) {
        return FrameCaptureResult::Continue;
    }

    std::vector<double> sorted = g_frameTimesMs;
    std::ranges::sort(sorted);
    const size_t n = sorted.size();
    const double medianFrameMs =
        (n % 2uz == 1uz) ? sorted[n / 2uz] : std::midpoint(sorted[n / 2uz - 1uz], sorted[n / 2uz]);
    const double sumMs = std::ranges::fold_left(sorted, 0.0, std::plus{});
    const double avgFrameMs = sumMs / static_cast<double>(n);
    const double minFrameMs = sorted.front();
    const double maxFrameMs = sorted.back();
    const double fps = (medianFrameMs > 0.0) ? (1000.0 / medianFrameMs) : 0.0;

    std::println(
        "PERF: frames={} medianFrameMs={:.3f} avgFrameMs={:.3f} minFrameMs={:.3f} maxFrameMs={:.3f} fps={:.2f}", n,
        medianFrameMs, avgFrameMs, minFrameMs, maxFrameMs, fps);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, readFBO);
    if (readFBO != 0) {
        glReadBuffer(GL_COLOR_ATTACHMENT0);
    }
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    const size_t byteCount = static_cast<size_t>(windowWidth) * static_cast<size_t>(windowHeight) * 3uz;
    std::vector<unsigned char> rgb(byteCount);
    glReadPixels(0, 0, windowWidth, windowHeight, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());

    stbi_flip_vertically_on_write(1);
    const std::string outputPathStr = options.outputImagePath.string();
    std::string ext = options.outputImagePath.extension().string();
    std::ranges::transform(ext, ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    int writeOk = 0;
    if (ext == ".jpg" || ext == ".jpeg") {
        writeOk = stbi_write_jpg(outputPathStr.c_str(), windowWidth, windowHeight, 3, rgb.data(), 95);
    } else if (ext == ".bmp") {
        writeOk = stbi_write_bmp(outputPathStr.c_str(), windowWidth, windowHeight, 3, rgb.data());
    } else {
        writeOk = stbi_write_png(outputPathStr.c_str(), windowWidth, windowHeight, 3, rgb.data(), windowWidth * 3);
    }

    if (writeOk == 0) {
        std::println(stderr, "ERROR: Failed to write output image to \"{}\"", outputPathStr);
        std::fflush(stdout);
        std::fflush(stderr);
        if (!options.offscreen) {
            std::exit(1);
        }
        return FrameCaptureResult::Failed;
    }

    std::println("Saved rendered frame to {} ({}x{})", outputPathStr, windowWidth, windowHeight);
    std::fflush(stdout);
    if (!options.offscreen) {
        std::exit(0);
    }
    return FrameCaptureResult::Captured;
}

void calculateFPS(int &frameCount, int &currentTime, int &previousTime, float &fps) {
    using namespace std::chrono_literals;

    frameCount++;
    currentTime = glutGet(GLUT_ELAPSED_TIME);

    const auto elapsed = std::chrono::milliseconds(currentTime - previousTime);

    if (elapsed > 1s) {
        fps = static_cast<float>(std::exchange(frameCount, 0)) / std::chrono::duration<float>(elapsed).count();
        previousTime = currentTime;

        std::println("FPS: {}", fps);
    }
}
