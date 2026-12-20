#include "Apps/AppUtils.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <numeric>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <GL/glew.h>
#include <GL/glut.h>
#include <opencv2/opencv.hpp>

namespace {

int g_renderedFrames = 0;
bool g_timingActive = false;
std::chrono::steady_clock::time_point g_frameStartTime;
std::vector<double> g_frameTimesMs;

} // namespace

bool equalsIgnoreCase(const char *a, const char *b) {
    if (a == nullptr || b == nullptr)
        return false;

    while (*a != '\0' && *b != '\0') {
        unsigned char ca = static_cast<unsigned char>(*a);
        unsigned char cb = static_cast<unsigned char>(*b);
        if (std::tolower(ca) != std::tolower(cb))
            return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static void printUsage(const char *progName) {
    fprintf(stderr,
            "Usage: %s <scene_config_file> [--output <image_path>] [--technique <name>] [--frames <N>] [--width <W>] "
            "[--height <H>] [--offscreen]\n"
            "Example: %s Configs/Armadillo.txt\n",
            progName, progName);
}

bool parseAppArguments(int argc, char **argv, AppOptions &options) {
    if (argc < 2) {
        printUsage(argv[0]);
        return false;
    }

    options.configFile = argv[1];
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            options.outputImagePath = argv[++i];
        } else if (strcmp(argv[i], "--technique") == 0 && i + 1 < argc) {
            options.technique = argv[++i];
        } else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            char *endPtr = nullptr;
            long frames = strtol(argv[++i], &endPtr, 10);
            if (endPtr == nullptr || *endPtr != '\0' || frames < 1) {
                fprintf(stderr, "ERROR: --frames must be a positive integer (got \"%s\")\n", argv[i]);
                printUsage(argv[0]);
                return false;
            }
            options.benchmarkFrames = static_cast<int>(frames);
        } else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
            char *endPtr = nullptr;
            long width = strtol(argv[++i], &endPtr, 10);
            if (endPtr == nullptr || *endPtr != '\0' || width < 1) {
                fprintf(stderr, "ERROR: --width must be a positive integer (got \"%s\")\n", argv[i]);
                printUsage(argv[0]);
                return false;
            }
            options.width = static_cast<int>(width);
        } else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
            char *endPtr = nullptr;
            long height = strtol(argv[++i], &endPtr, 10);
            if (endPtr == nullptr || *endPtr != '\0' || height < 1) {
                fprintf(stderr, "ERROR: --height must be a positive integer (got \"%s\")\n", argv[i]);
                printUsage(argv[0]);
                return false;
            }
            options.height = static_cast<int>(height);
        } else if (strcmp(argv[i], "--offscreen") == 0) {
            options.offscreen = true;
        } else {
            fprintf(stderr, "Unknown or incomplete option: %s\n", argv[i]);
            printUsage(argv[0]);
            return false;
        }
    }

    if (options.offscreen && options.outputImagePath == nullptr) {
        fprintf(stderr, "ERROR: --offscreen requires --output <image_path>\n");
        printUsage(argv[0]);
        return false;
    }

    return true;
}

bool createOffscreenTarget(int width, int height, OffscreenTarget &target) {
    destroyOffscreenTarget(target);

    if (width < 1 || height < 1) {
        fprintf(stderr, "ERROR: Invalid offscreen target dimensions (%dx%d)\n", width, height);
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

    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    target.fbo = fbo;
    target.colorTexture = colorTex;
    target.depthStencilRbo = depthStencilRbo;
    target.width = width;
    target.height = height;

    if (status != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "ERROR: Offscreen framebuffer incomplete (status=0x%x) for %dx%d\n", status, width, height);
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
    if (options.outputImagePath == nullptr)
        return;

    if (g_renderedFrames >= 1) {
        g_frameStartTime = std::chrono::steady_clock::now();
        g_timingActive = true;
    } else {
        g_timingActive = false;
    }
}

FrameCaptureResult endFrameAndMaybeCapture(const AppOptions &options, int windowWidth, int windowHeight,
                                           unsigned int readFBO) {
    if (options.outputImagePath == nullptr)
        return FrameCaptureResult::Continue;

    glFinish();

    if (g_renderedFrames == 0) {
        g_renderedFrames++;
        g_timingActive = false;
        return FrameCaptureResult::Continue;
    }

    if (g_timingActive) {
        auto frameEndTime = std::chrono::steady_clock::now();
        double elapsedMs = std::chrono::duration<double, std::milli>(frameEndTime - g_frameStartTime).count();
        g_frameTimesMs.push_back(elapsedMs);
        g_timingActive = false;
    }

    g_renderedFrames++;
    if (static_cast<int>(g_frameTimesMs.size()) < options.benchmarkFrames)
        return FrameCaptureResult::Continue;

    std::vector<double> sorted = g_frameTimesMs;
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    double medianFrameMs = (n % 2 == 1) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    double sumMs = std::accumulate(sorted.begin(), sorted.end(), 0.0);
    double avgFrameMs = sumMs / static_cast<double>(n);
    double minFrameMs = sorted.front();
    double maxFrameMs = sorted.back();
    double fps = (medianFrameMs > 0.0) ? (1000.0 / medianFrameMs) : 0.0;

    printf("PERF: frames=%zu medianFrameMs=%.3f avgFrameMs=%.3f minFrameMs=%.3f maxFrameMs=%.3f fps=%.2f\n", n,
           medianFrameMs, avgFrameMs, minFrameMs, maxFrameMs, fps);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, readFBO);
    if (readFBO != 0)
        glReadBuffer(GL_COLOR_ATTACHMENT0);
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
        fprintf(stderr, "ERROR: Failed to write output image to \"%s\"\n", options.outputImagePath);
        fflush(stdout);
        fflush(stderr);
        if (!options.offscreen)
            exit(1);
        return FrameCaptureResult::Failed;
    }

    printf("Saved rendered frame to %s (%dx%d)\n", options.outputImagePath, windowWidth, windowHeight);
    fflush(stdout);
    if (!options.offscreen)
        exit(0);
    return FrameCaptureResult::Captured;
}

void calculateFPS(int &frameCount, int &currentTime, int &previousTime, float &fps) {
    frameCount++;
    currentTime = glutGet(GLUT_ELAPSED_TIME);

    int timeInterval = currentTime - previousTime;

    if (timeInterval > 1000) {
        fps = frameCount / (timeInterval / 1000.0f);
        previousTime = currentTime;
        frameCount = 0;

        printf("FPS: %f\n", fps);
    }
}
