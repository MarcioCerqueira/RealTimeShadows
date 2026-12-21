#include "Apps/AppUtils.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <format>
#include <iostream>
#include <numeric>
#include <optional>
#include <ranges>
#include <string>
#include <system_error>
#include <utility>
#include <vector>
#include <GL/glew.h>
#include <GL/glut.h>
#include <opencv2/opencv.hpp>

namespace {

int g_renderedFrames = 0;
bool g_timingActive = false;
std::chrono::steady_clock::time_point g_frameStartTime;
std::vector<double> g_frameTimesMs;

void printUsage(std::string_view progName) {
    std::cerr << "Usage: " << progName
              << " <scene_config_file> [--output <image_path>] [--technique <name>] [--frames <N>] [--width <W>] "
                 "[--height <H>] [--offscreen]\n"
              << "Example: " << progName << " Configs/Armadillo.txt\n";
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
    return std::ranges::equal(a, b, [](char ca, char cb) {
        return std::tolower(static_cast<unsigned char>(ca)) == std::tolower(static_cast<unsigned char>(cb));
    });
}

bool parseAppArguments(std::span<char *const> args, AppOptions &options) {
    using namespace std::string_view_literals;
    if (args.size() < 2) {
        printUsage(!args.empty() ? std::string_view(args[0]) : "RealTimeShadows"sv);
        return false;
    }

    const std::string_view progName = args[0];
    options.configFile = args[1];
    for (size_t i = 2; i < args.size(); i++) {
        const std::string_view arg = args[i];
        const auto parseIntOption = [&](std::string_view flag, int &target) {
            const std::string_view val = args[++i];
            if (const auto parsed = parsePositiveInt(val); parsed) {
                target = *parsed;
                return true;
            }
            std::cerr << std::format("ERROR: {} must be a positive integer (got \"{}\")\n", flag, val);
            printUsage(progName);
            return false;
        };

        if (arg == "--output" && i + 1 < args.size()) {
            options.outputImagePath = args[++i];
        } else if (arg == "--technique" && i + 1 < args.size()) {
            options.technique = args[++i];
        } else if (arg == "--frames" && i + 1 < args.size()) {
            if (!parseIntOption("--frames", options.benchmarkFrames)) {
                return false;
            }
        } else if (arg == "--width" && i + 1 < args.size()) {
            if (!parseIntOption("--width", options.width)) {
                return false;
            }
        } else if (arg == "--height" && i + 1 < args.size()) {
            if (!parseIntOption("--height", options.height)) {
                return false;
            }
        } else if (arg == "--offscreen") {
            options.offscreen = true;
        } else {
            std::cerr << std::format("Unknown or incomplete option: {}\n", arg);
            printUsage(progName);
            return false;
        }
    }

    if (options.offscreen && options.outputImagePath.empty()) {
        std::cerr << "ERROR: --offscreen requires --output <image_path>\n";
        printUsage(progName);
        return false;
    }

    return true;
}

bool createOffscreenTarget(int width, int height, OffscreenTarget &target) {
    destroyOffscreenTarget(target);

    if (width < 1 || height < 1) {
        std::cerr << std::format("ERROR: Invalid offscreen target dimensions ({}x{})\n", width, height);
        return false;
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

    target = OffscreenTarget{
        .fbo = fbo, .colorTexture = colorTex, .depthStencilRbo = depthStencilRbo, .width = width, .height = height};

    if (status != GL_FRAMEBUFFER_COMPLETE) {
        std::cerr << std::format("ERROR: Offscreen framebuffer incomplete (status=0x{:x}) for {}x{}\n", status, width,
                                 height);
        destroyOffscreenTarget(target);
        return false;
    }

    return true;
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
    const double medianFrameMs = (n % 2 == 1) ? sorted[n / 2] : std::midpoint(sorted[n / 2 - 1], sorted[n / 2]);
    const double sumMs = std::reduce(std::cbegin(sorted), std::cend(sorted), 0.0);
    const double avgFrameMs = sumMs / static_cast<double>(n);
    const double minFrameMs = sorted.front();
    const double maxFrameMs = sorted.back();
    const double fps = (medianFrameMs > 0.0) ? (1000.0 / medianFrameMs) : 0.0;

    std::cout << std::format(
        "PERF: frames={} medianFrameMs={:.3f} avgFrameMs={:.3f} minFrameMs={:.3f} maxFrameMs={:.3f} fps={:.2f}\n", n,
        medianFrameMs, avgFrameMs, minFrameMs, maxFrameMs, fps);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, readFBO);
    if (readFBO != 0) {
        glReadBuffer(GL_COLOR_ATTACHMENT0);
    }
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    cv::Mat rgb(windowHeight, windowWidth, CV_8UC3);
    glReadPixels(0, 0, windowWidth, windowHeight, GL_RGB, GL_UNSIGNED_BYTE, rgb.data);

    cv::Mat flipped;
    cv::flip(rgb, flipped, 0);

    cv::Mat bgr;
#if defined(CV_MAJOR_VERSION) && CV_MAJOR_VERSION < 3
    cv::cvtColor(flipped, bgr, CV_RGB2BGR);
#else
    cv::cvtColor(flipped, bgr, cv::COLOR_RGB2BGR);
#endif

    const std::string outputPathStr = options.outputImagePath.string();
    if (!cv::imwrite(outputPathStr, bgr)) {
        std::cerr << "ERROR: Failed to write output image to \"" << outputPathStr << "\"\n";
        std::cout.flush();
        std::cerr.flush();
        if (!options.offscreen) {
            std::exit(1);
        }
        return FrameCaptureResult::Failed;
    }

    std::cout << std::format("Saved rendered frame to {} ({}x{})\n", outputPathStr, windowWidth, windowHeight);
    std::cout.flush();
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

        std::cout << "FPS: " << fps << '\n';
    }
}
