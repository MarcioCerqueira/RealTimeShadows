#include "Apps/AppUtils.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <GL/glew.h>
#include <GL/glut.h>
#include <opencv2/opencv.hpp>

namespace {

int g_renderedFrames = 0;
bool g_timingActive = false;
std::chrono::steady_clock::time_point g_frameStartTime;
std::vector<double> g_frameTimesMs;

void printUsage(const std::string &progName) {
    std::cerr << "Usage: " << progName
              << " <scene_config_file> [--output <image_path>] [--technique <name>] [--frames <N>] [--width <W>] "
                 "[--height <H>] [--offscreen]\n"
              << "Example: " << progName << " Configs/Armadillo.txt\n";
}

bool parsePositiveInt(const std::string &text, int &outValue) {
    try {
        size_t pos = 0;
        const int value = std::stoi(text, &pos, 10);
        if (pos != text.size() || value < 1) {
            return false;
        }
        outValue = value;
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

} // namespace

bool equalsIgnoreCase(const std::string &a, const std::string &b) {
    if (a.size() != b.size()) {
        return false;
    }
    return std::equal(a.begin(), a.end(), b.begin(), [](char ca, char cb) {
        return std::tolower(static_cast<unsigned char>(ca)) == std::tolower(static_cast<unsigned char>(cb));
    });
}

bool parseAppArguments(int argc, char **argv, AppOptions &options) {
    if (argc < 2) {
        printUsage(argc > 0 ? std::string(argv[0]) : std::string("RealTimeShadows"));
        return false;
    }

    const std::string progName = argv[0];
    options.configFile = argv[1];
    for (int i = 2; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--output" && i + 1 < argc) {
            options.outputImagePath = argv[++i];
        } else if (arg == "--technique" && i + 1 < argc) {
            options.technique = argv[++i];
        } else if (arg == "--frames" && i + 1 < argc) {
            const std::string val = argv[++i];
            if (!parsePositiveInt(val, options.benchmarkFrames)) {
                std::cerr << "ERROR: --frames must be a positive integer (got \"" << val << "\")\n";
                printUsage(progName);
                return false;
            }
        } else if (arg == "--width" && i + 1 < argc) {
            const std::string val = argv[++i];
            if (!parsePositiveInt(val, options.width)) {
                std::cerr << "ERROR: --width must be a positive integer (got \"" << val << "\")\n";
                printUsage(progName);
                return false;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            const std::string val = argv[++i];
            if (!parsePositiveInt(val, options.height)) {
                std::cerr << "ERROR: --height must be a positive integer (got \"" << val << "\")\n";
                printUsage(progName);
                return false;
            }
        } else if (arg == "--offscreen") {
            options.offscreen = true;
        } else {
            std::cerr << "Unknown or incomplete option: " << arg << '\n';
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
        std::cerr << "ERROR: Invalid offscreen target dimensions (" << width << "x" << height << ")\n";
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

    target.fbo = fbo;
    target.colorTexture = colorTex;
    target.depthStencilRbo = depthStencilRbo;
    target.width = width;
    target.height = height;

    if (status != GL_FRAMEBUFFER_COMPLETE) {
        std::cerr << "ERROR: Offscreen framebuffer incomplete (status=0x" << std::hex << status << std::dec << ") for "
                  << width << "x" << height << '\n';
        destroyOffscreenTarget(target);
        return false;
    }

    return true;
}

void destroyOffscreenTarget(OffscreenTarget &target) {
    if (target.fbo != 0) {
        GLuint fbo = target.fbo;
        glDeleteFramebuffers(1, &fbo);
        target.fbo = 0;
    }
    if (target.colorTexture != 0) {
        GLuint tex = target.colorTexture;
        glDeleteTextures(1, &tex);
        target.colorTexture = 0;
    }
    if (target.depthStencilRbo != 0) {
        GLuint rbo = target.depthStencilRbo;
        glDeleteRenderbuffers(1, &rbo);
        target.depthStencilRbo = 0;
    }
    target.width = 0;
    target.height = 0;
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

    if (g_timingActive) {
        const auto frameEndTime = std::chrono::steady_clock::now();
        const double elapsedMs = std::chrono::duration<double, std::milli>(frameEndTime - g_frameStartTime).count();
        g_frameTimesMs.push_back(elapsedMs);
        g_timingActive = false;
    }

    g_renderedFrames++;
    if (static_cast<int>(g_frameTimesMs.size()) < options.benchmarkFrames) {
        return FrameCaptureResult::Continue;
    }

    std::vector<double> sorted = g_frameTimesMs;
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    const double medianFrameMs = (n % 2 == 1) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    const double sumMs = std::accumulate(sorted.begin(), sorted.end(), 0.0);
    const double avgFrameMs = sumMs / static_cast<double>(n);
    const double minFrameMs = sorted.front();
    const double maxFrameMs = sorted.back();
    const double fps = (medianFrameMs > 0.0) ? (1000.0 / medianFrameMs) : 0.0;

    std::printf("PERF: frames=%zu medianFrameMs=%.3f avgFrameMs=%.3f minFrameMs=%.3f maxFrameMs=%.3f fps=%.2f\n", n,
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

    if (!cv::imwrite(options.outputImagePath, bgr)) {
        std::cerr << "ERROR: Failed to write output image to \"" << options.outputImagePath << "\"\n";
        std::cout.flush();
        std::cerr.flush();
        if (!options.offscreen) {
            std::exit(1);
        }
        return FrameCaptureResult::Failed;
    }

    std::cout << "Saved rendered frame to " << options.outputImagePath << " (" << windowWidth << "x" << windowHeight
              << ")\n";
    std::cout.flush();
    if (!options.offscreen) {
        std::exit(0);
    }
    return FrameCaptureResult::Captured;
}

void calculateFPS(int &frameCount, int &currentTime, int &previousTime, float &fps) {
    frameCount++;
    currentTime = glutGet(GLUT_ELAPSED_TIME);

    const int timeInterval = currentTime - previousTime;

    if (timeInterval > 1000) {
        fps = static_cast<float>(frameCount) / (static_cast<float>(timeInterval) / 1000.0f);
        previousTime = currentTime;
        frameCount = 0;

        std::cout << "FPS: " << fps << '\n';
    }
}
