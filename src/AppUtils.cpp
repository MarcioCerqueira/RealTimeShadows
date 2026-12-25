#include "AppUtils.h"

#include <algorithm>
#include <array>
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

struct FrameTimingSample {
    double totalMs = 0.0;
    double preprocessMs = 0.0;
    double shadowPrepMs = 0.0;
    double renderMs = 0.0;
};

int g_renderedFrames = 0;
bool g_timingActive = false;
bool g_clockFinished = false;
bool g_shadowPrepTimingUsed = false;
std::chrono::steady_clock::time_point g_frameStartTime;
std::chrono::steady_clock::time_point g_frameEndTime;
double g_currentPreprocessMs = 0.0;
double g_currentShadowPrepMs = 0.0;
GLuint g_shadowPrepStartQuery = 0u;
GLuint g_shadowPrepEndQuery = 0u;
std::vector<FrameTimingSample> g_frameSamples;

double computeMedian(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::ranges::sort(values);
    const size_t n = values.size();
    return (n % 2uz == 1uz) ? values[n / 2uz] : std::midpoint(values[n / 2uz - 1uz], values[n / 2uz]);
}

std::string formatUsage(std::string_view progName) {
    return std::format(
        "Usage: {} <scene_config_file> [--output <image_path>] [--technique <name>] [--warmup <N>] [--frames <N>] "
        "[--width <W>] [--height <H>] [--offscreen]\nExample: {} Configs/Armadillo.txt",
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
        } else if (arg == "--warmup" && i + 1uz < args.size()) {
            if (auto res = parseIntOption("--warmup", options.warmupFrames); !res) {
                return std::unexpected(std::move(res.error()));
            }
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

    glCreateFramebuffers(1, &fbo);
    glCreateTextures(GL_TEXTURE_2D, 1, &colorTex);
    glCreateRenderbuffers(1, &depthStencilRbo);

    glTextureStorage2D(colorTex, 1, GL_RGBA8, width, height);
    glTextureParameteri(colorTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(colorTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(colorTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(colorTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glNamedRenderbufferStorage(depthStencilRbo, GL_DEPTH24_STENCIL8, width, height);

    glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, colorTex, 0);
    glNamedFramebufferRenderbuffer(fbo, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depthStencilRbo);
    glNamedFramebufferDrawBuffer(fbo, GL_COLOR_ATTACHMENT0);
    glNamedFramebufferReadBuffer(fbo, GL_COLOR_ATTACHMENT0);

    const GLenum status = glCheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER);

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
    g_currentPreprocessMs = 0.0;
    g_currentShadowPrepMs = 0.0;
    g_shadowPrepTimingUsed = false;
    g_clockFinished = false;

    if (options.outputImagePath.empty()) {
        g_timingActive = false;
        return;
    }

    if (g_renderedFrames >= options.warmupFrames) {
        g_frameStartTime = std::chrono::steady_clock::now();
        g_timingActive = true;
    } else {
        g_timingActive = false;
    }
}

void recordFramePreprocessMs(double ms) noexcept {
    if (!g_timingActive) {
        return;
    }
    g_currentPreprocessMs += std::max(0.0, ms);
}

void beginShadowPrepGpuTiming() noexcept {
    if (!g_timingActive) {
        return;
    }
    if (g_shadowPrepStartQuery == 0u || g_shadowPrepEndQuery == 0u) {
        std::array<GLuint, 2> queries{};
        glCreateQueries(GL_TIMESTAMP, static_cast<GLsizei>(queries.size()), queries.data());
        g_shadowPrepStartQuery = queries[0];
        g_shadowPrepEndQuery = queries[1];
    }
    glQueryCounter(g_shadowPrepStartQuery, GL_TIMESTAMP);
}

void endShadowPrepGpuTiming() noexcept {
    if (!g_timingActive || g_shadowPrepEndQuery == 0u) {
        return;
    }
    glQueryCounter(g_shadowPrepEndQuery, GL_TIMESTAMP);
    g_shadowPrepTimingUsed = true;
}

void finishFrameClock(const AppOptions &options) noexcept {
    if (options.outputImagePath.empty()) {
        return;
    }

    glFinish();

    if (g_timingActive) {
        g_frameEndTime = std::chrono::steady_clock::now();
        g_clockFinished = true;
        if (g_shadowPrepTimingUsed && g_shadowPrepStartQuery != 0u && g_shadowPrepEndQuery != 0u) {
            GLuint64 startNs = 0u;
            GLuint64 endNs = 0u;
            glGetQueryObjectui64v(g_shadowPrepStartQuery, GL_QUERY_RESULT, &startNs);
            glGetQueryObjectui64v(g_shadowPrepEndQuery, GL_QUERY_RESULT, &endNs);
            g_currentShadowPrepMs = (endNs > startNs) ? static_cast<double>(endNs - startNs) * 1e-6 : 0.0;
        }
    }
}

void cleanupFrameTiming() noexcept {
    if (g_shadowPrepStartQuery != 0u || g_shadowPrepEndQuery != 0u) {
        const std::array<GLuint, 2> queries{g_shadowPrepStartQuery, g_shadowPrepEndQuery};
        glDeleteQueries(static_cast<GLsizei>(queries.size()), queries.data());
        g_shadowPrepStartQuery = 0u;
        g_shadowPrepEndQuery = 0u;
    }
}

FrameCaptureResult endFrameAndMaybeCapture(const AppOptions &options, int windowWidth, int windowHeight,
                                           unsigned int readFBO) {
    if (options.outputImagePath.empty()) {
        return FrameCaptureResult::Continue;
    }

    if (!g_clockFinished) {
        finishFrameClock(options);
    }

    if (g_renderedFrames < options.warmupFrames) {
        g_renderedFrames++;
        g_timingActive = false;
        g_clockFinished = false;
        return FrameCaptureResult::Continue;
    }

    if (std::exchange(g_timingActive, false)) {
        const double totalMs = std::chrono::duration<double, std::milli>(g_frameEndTime - g_frameStartTime).count();
        const double preMs = std::min(g_currentPreprocessMs, totalMs);
        const double shadowPrepMs = std::min(g_currentShadowPrepMs, std::max(0.0, totalMs - preMs));
        const double renderMs = std::max(0.0, totalMs - preMs - shadowPrepMs);
        g_frameSamples.push_back(FrameTimingSample{
            .totalMs = totalMs,
            .preprocessMs = preMs,
            .shadowPrepMs = shadowPrepMs,
            .renderMs = renderMs,
        });
    }
    g_clockFinished = false;

    g_renderedFrames++;
    if (std::cmp_less(g_frameSamples.size(), options.benchmarkFrames)) {
        return FrameCaptureResult::Continue;
    }

    std::vector<double> totals;
    std::vector<double> preprocesses;
    std::vector<double> shadowPreps;
    totals.reserve(g_frameSamples.size());
    preprocesses.reserve(g_frameSamples.size());
    shadowPreps.reserve(g_frameSamples.size());
    for (const auto &s : g_frameSamples) {
        totals.push_back(s.totalMs);
        preprocesses.push_back(s.preprocessMs);
        shadowPreps.push_back(s.shadowPrepMs);
    }

    std::ranges::sort(totals);
    const size_t n = totals.size();
    const double medianFrameMs = computeMedian(totals);
    const double sumMs = std::ranges::fold_left(totals, 0.0, std::plus{});
    const double avgFrameMs = sumMs / static_cast<double>(n);
    const double minFrameMs = totals.front();
    const double maxFrameMs = totals.back();
    const double fps = (medianFrameMs > 0.0) ? (1000.0 / medianFrameMs) : 0.0;

    const double medianPreprocessMs = std::min(computeMedian(std::move(preprocesses)), medianFrameMs);
    const double medianShadowPrepMs =
        std::min(computeMedian(std::move(shadowPreps)), std::max(0.0, medianFrameMs - medianPreprocessMs));
    const double medianRenderMs = std::max(0.0, medianFrameMs - medianPreprocessMs - medianShadowPrepMs);

    std::println(
        "PERF: frames={} medianFrameMs={:.3f} avgFrameMs={:.3f} minFrameMs={:.3f} maxFrameMs={:.3f} fps={:.2f} "
        "warmup={} preprocessMs={:.3f} shadowPrepMs={:.3f} renderMs={:.3f}",
        n, medianFrameMs, avgFrameMs, minFrameMs, maxFrameMs, fps, options.warmupFrames, medianPreprocessMs,
        medianShadowPrepMs, medianRenderMs);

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
