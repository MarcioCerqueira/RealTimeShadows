#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#include "ReportGenerator.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

struct TestOptions {
    std::string appExecutable;
    std::string sceneConfig;
    std::filesystem::path outputPath;
    std::filesystem::path referencePath;
    std::string testName;
    std::filesystem::path metricsFile;
    std::string technique;
    std::string category;
    int warmupFrames = 0;
    int frames = 0;
    int expectedWidth = 0;
    int expectedHeight = 0;
    bool offscreen = false;
    std::optional<double> maxFrameMs;
    std::optional<double> minPsnrDb;
    std::optional<double> minSsim;
    double perfScale = 1.0;
};

struct ReferenceMetrics {
    double psnrDb = 0.0;
    double ssim = 0.0;
    double rmse = 0.0;
    double diffPixelPct = 0.0;
};

struct PerfMetrics {
    int frames = 0;
    int warmupFrames = 0;
    double medianFrameMs = 0.0;
    double avgFrameMs = 0.0;
    double minFrameMs = 0.0;
    double maxFrameMs = 0.0;
    double fps = 0.0;
    double preprocessMs = 0.0;
    double shadowPrepMs = 0.0;
    double renderMs = 0.0;
};

#ifdef _WIN32
std::string quoteWindowsArg(std::string_view arg) {
    std::string quoted;
    quoted.reserve(arg.size() + 2);
    quoted.push_back('"');
    for (char c : arg) {
        if (c == '"') {
            quoted.push_back('\\');
        }
        quoted.push_back(c);
    }
    quoted.push_back('"');
    return quoted;
}
#endif

void printUsage(const char *progName) {
    std::println(stderr,
                 "Usage: {} <app_executable> <scene_config> <output_image_path>"
                 " [--technique <name>] [--category <name>] [--warmup <N>] [--frames <N>] [--width <W>] [--height <H>]"
                 " [--offscreen]"
                 " [--max-frame-ms <ms>] [--perf-scale <scale>]"
                 " [--reference <path>] [--min-psnr <dB>] [--min-ssim <0..1>]"
                 " [--test-name <name>] [--metrics-file <path>]",
                 progName);
}

std::optional<double> parseDoubleArg(const char *value) {
    char *endPtr = nullptr;
    const double parsed = std::strtod(value, &endPtr);
    if (endPtr == nullptr || *endPtr != '\0') {
        return std::nullopt;
    }
    return parsed;
}

std::optional<int> parseIntArg(std::string_view value) {
    int parsed = 0;
    const char *const end = value.data() + value.size();
    if (const auto [ptr, ec] =
            std::from_chars(value.data(), end, parsed); // NOLINT(bugprone-suspicious-stringview-data-usage)
        ec == std::errc{} && ptr == end) {
        return parsed;
    }
    return std::nullopt;
}

bool parseArgs(std::span<char *const> args, TestOptions &opts) {
    if (args.size() < 4) {
        printUsage(args[0]);
        return false;
    }

    opts.appExecutable = args[1];
    opts.sceneConfig = args[2];
    opts.outputPath = args[3];

    for (size_t i = 4; i < args.size(); i++) {
        const std::string_view arg = args[i];
        const auto parseOption = [&](std::string_view flag, auto parseFn, auto &target, auto minValue) {
            const char *rawValue = args[++i];
            const auto parsed = parseFn(rawValue);
            if (!parsed || *parsed < minValue) {
                std::println(stderr, "FAIL: Invalid {} value: {}", flag, rawValue);
                return false;
            }
            target = *parsed;
            return true;
        };

        if (arg == "--technique" && i + 1 < args.size()) {
            opts.technique = args[++i];
        } else if (arg == "--category" && i + 1 < args.size()) {
            opts.category = args[++i];
        } else if (arg == "--warmup" && i + 1 < args.size()) {
            if (!parseOption("--warmup", parseIntArg, opts.warmupFrames, 1)) {
                return false;
            }
        } else if (arg == "--frames" && i + 1 < args.size()) {
            if (!parseOption("--frames", parseIntArg, opts.frames, 1)) {
                return false;
            }
        } else if (arg == "--width" && i + 1 < args.size()) {
            if (!parseOption("--width", parseIntArg, opts.expectedWidth, 1)) {
                return false;
            }
        } else if (arg == "--height" && i + 1 < args.size()) {
            if (!parseOption("--height", parseIntArg, opts.expectedHeight, 1)) {
                return false;
            }
        } else if (arg == "--offscreen") {
            opts.offscreen = true;
        } else if (arg == "--max-frame-ms" && i + 1 < args.size()) {
            double maxMs = 0.0;
            if (!parseOption("--max-frame-ms", parseDoubleArg, maxMs, 0.0)) {
                return false;
            }
            opts.maxFrameMs = maxMs;
        } else if (arg == "--perf-scale" && i + 1 < args.size()) {
            if (!parseOption("--perf-scale", parseDoubleArg, opts.perfScale, 0.0)) {
                return false;
            }
        } else if (arg == "--reference" && i + 1 < args.size()) {
            opts.referencePath = args[++i];
        } else if (arg == "--min-psnr" && i + 1 < args.size()) {
            double minPsnr = 0.0;
            if (!parseOption("--min-psnr", parseDoubleArg, minPsnr, 0.0)) {
                return false;
            }
            opts.minPsnrDb = minPsnr;
        } else if (arg == "--min-ssim" && i + 1 < args.size()) {
            double minSsim = 0.0;
            if (!parseOption("--min-ssim", parseDoubleArg, minSsim, 0.0)) {
                return false;
            }
            if (minSsim > 1.0) {
                std::println(stderr, "FAIL: Invalid --min-ssim value: {} (must be in [0, 1])", minSsim);
                return false;
            }
            opts.minSsim = minSsim;
        } else if (arg == "--test-name" && i + 1 < args.size()) {
            opts.testName = args[++i];
        } else if (arg == "--metrics-file" && i + 1 < args.size()) {
            opts.metricsFile = args[++i];
        } else {
            std::println(stderr, "FAIL: Unknown or incomplete option: {}", arg);
            printUsage(args[0]);
            return false;
        }
    }

    return true;
}

int runProcess(const TestOptions &opts, std::string &capturedOutput) {
    capturedOutput.clear();
    const std::string outputImage = opts.outputPath.string();

#ifdef _WIN32
    std::string cmdLine = quoteWindowsArg(opts.appExecutable) + " " + quoteWindowsArg(opts.sceneConfig) + " --output " +
                          quoteWindowsArg(outputImage);
    if (!opts.technique.empty()) {
        cmdLine += " --technique " + quoteWindowsArg(opts.technique);
    }
    if (opts.warmupFrames > 0) {
        cmdLine += " --warmup " + std::to_string(opts.warmupFrames);
    }
    if (opts.frames > 0) {
        cmdLine += " --frames " + std::to_string(opts.frames);
    }
    if (opts.expectedWidth > 0) {
        cmdLine += " --width " + std::to_string(opts.expectedWidth);
    }
    if (opts.expectedHeight > 0) {
        cmdLine += " --height " + std::to_string(opts.expectedHeight);
    }
    if (opts.offscreen) {
        cmdLine += " --offscreen";
    }

    SECURITY_ATTRIBUTES sa;
    ZeroMemory(&sa, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    sa.lpSecurityDescriptor = nullptr;

    HANDLE readPipe = nullptr;
    HANDLE writePipe = nullptr;
    if (!CreatePipe(&readPipe, &writePipe, &sa, 0)) {
        std::println(stderr, "FAIL: CreatePipe failed with error {}", GetLastError());
        return -1;
    }

    if (!SetHandleInformation(readPipe, HANDLE_FLAG_INHERIT, 0)) {
        std::println(stderr, "FAIL: SetHandleInformation failed with error {}", GetLastError());
        CloseHandle(readPipe);
        CloseHandle(writePipe);
        return -1;
    }

    STARTUPINFOA si;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    si.hStdOutput = writePipe;
    si.hStdError = writePipe;
    si.dwFlags |= STARTF_USESTDHANDLES;

    PROCESS_INFORMATION pi;
    ZeroMemory(&pi, sizeof(pi));

    auto mutableCmd = cmdLine | std::ranges::to<std::vector<char>>();
    mutableCmd.push_back('\0');

    if (!CreateProcessA(nullptr, mutableCmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        std::println(stderr, "FAIL: CreateProcessA failed with error {} for command: {}", GetLastError(), cmdLine);
        CloseHandle(readPipe);
        CloseHandle(writePipe);
        return -1;
    }

    // Close write end in parent immediately so ReadFile terminates with EOF when child exits.
    CloseHandle(writePipe);

    std::array<char, 4'096> buffer{};
    DWORD bytesRead = 0;
    while (ReadFile(readPipe, buffer.data(), static_cast<DWORD>(buffer.size()), &bytesRead, nullptr) && bytesRead > 0) {
        capturedOutput.append(buffer.data(), bytesRead);
    }
    CloseHandle(readPipe);

    WaitForSingleObject(pi.hProcess, INFINITE);

    DWORD exitCode = 1;
    if (!GetExitCodeProcess(pi.hProcess, &exitCode)) {
        std::println(stderr, "FAIL: GetExitCodeProcess failed with error {}", GetLastError());
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return -1;
    }

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(exitCode);
#else
    int fds[2];
    if (pipe(fds) != 0) {
        std::println(stderr, "FAIL: pipe() failed");
        return -1;
    }

    pid_t pid = fork();
    if (pid < 0) {
        std::println(stderr, "FAIL: fork() failed");
        close(fds[0]);
        close(fds[1]);
        return -1;
    }

    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], STDOUT_FILENO);
        dup2(fds[1], STDERR_FILENO);
        close(fds[1]);

        std::string warmupStr = std::to_string(opts.warmupFrames);
        std::string framesStr = std::to_string(opts.frames);
        std::string widthStr = std::to_string(opts.expectedWidth);
        std::string heightStr = std::to_string(opts.expectedHeight);
        std::vector<char *> args;
        args.push_back(const_cast<char *>(opts.appExecutable.c_str()));
        args.push_back(const_cast<char *>(opts.sceneConfig.c_str()));
        args.push_back(const_cast<char *>("--output"));
        args.push_back(const_cast<char *>(outputImage.c_str()));
        if (!opts.technique.empty()) {
            args.push_back(const_cast<char *>("--technique"));
            args.push_back(const_cast<char *>(opts.technique.c_str()));
        }
        if (opts.warmupFrames > 0) {
            args.push_back(const_cast<char *>("--warmup"));
            args.push_back(const_cast<char *>(warmupStr.c_str()));
        }
        if (opts.frames > 0) {
            args.push_back(const_cast<char *>("--frames"));
            args.push_back(const_cast<char *>(framesStr.c_str()));
        }
        if (opts.expectedWidth > 0) {
            args.push_back(const_cast<char *>("--width"));
            args.push_back(const_cast<char *>(widthStr.c_str()));
        }
        if (opts.expectedHeight > 0) {
            args.push_back(const_cast<char *>("--height"));
            args.push_back(const_cast<char *>(heightStr.c_str()));
        }
        if (opts.offscreen) {
            args.push_back(const_cast<char *>("--offscreen"));
        }
        args.push_back(nullptr);
        execv(opts.appExecutable.c_str(), args.data());
        _exit(127);
    }

    close(fds[1]);
    std::array<char, 4'096> buffer{};
    ssize_t bytesRead = 0;
    while ((bytesRead = read(fds[0], buffer.data(), buffer.size())) > 0) {
        capturedOutput.append(buffer.data(), static_cast<size_t>(bytesRead));
    }
    close(fds[0]);

    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        std::println(stderr, "FAIL: waitpid() failed");
        return -1;
    }

    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    return -1;
#endif
}

std::optional<PerfMetrics> parsePerfMetrics(std::string_view output) {
    std::optional<PerfMetrics> result;
    for (const auto lineRange : output | std::views::split('\n')) {
        const std::string_view line(lineRange);
        if (line.starts_with("PERF:")) {
            const std::string lineStr(line);
            PerfMetrics metrics;
            if (const int parsed = std::sscanf(
                    lineStr.c_str(),
                    "PERF: frames=%d medianFrameMs=%lf avgFrameMs=%lf minFrameMs=%lf maxFrameMs=%lf fps=%lf "
                    "warmup=%d preprocessMs=%lf shadowPrepMs=%lf renderMs=%lf",
                    &metrics.frames, &metrics.medianFrameMs, &metrics.avgFrameMs, &metrics.minFrameMs,
                    &metrics.maxFrameMs, &metrics.fps, &metrics.warmupFrames, &metrics.preprocessMs,
                    &metrics.shadowPrepMs, &metrics.renderMs);
                parsed == 10) {
                result = metrics;
            } else if (const int fallbackParsed = std::sscanf(
                           lineStr.c_str(),
                           "PERF: frames=%d medianFrameMs=%lf avgFrameMs=%lf minFrameMs=%lf maxFrameMs=%lf fps=%lf",
                           &metrics.frames, &metrics.medianFrameMs, &metrics.avgFrameMs, &metrics.minFrameMs,
                           &metrics.maxFrameMs, &metrics.fps);
                       fallbackParsed == 6) {
                metrics.renderMs = metrics.medianFrameMs;
                result = metrics;
            }
        }
    }
    return result;
}

ReferenceMetrics computeReferenceMetrics(const unsigned char *testRgb, const unsigned char *refRgb, int width,
                                         int height) {
    const size_t totalPixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<double> testLuma(totalPixels);
    std::vector<double> refLuma(totalPixels);

    double sqErrSum = 0.0;
    long long diffPixels = 0;

    for (size_t i = 0uz; i < totalPixels; ++i) {
        const size_t base = i * 3uz;
        const double tr = static_cast<double>(testRgb[base + 0uz]);
        const double tg = static_cast<double>(testRgb[base + 1uz]);
        const double tb = static_cast<double>(testRgb[base + 2uz]);
        const double rr = static_cast<double>(refRgb[base + 0uz]);
        const double rg = static_cast<double>(refRgb[base + 1uz]);
        const double rb = static_cast<double>(refRgb[base + 2uz]);

        const double dr = tr - rr;
        const double dg = tg - rg;
        const double db = tb - rb;
        sqErrSum += dr * dr + dg * dg + db * db;

        if (std::max({std::abs(dr), std::abs(dg), std::abs(db)}) > 5.0) {
            diffPixels++;
        }

        testLuma[i] = 0.299 * tr + 0.587 * tg + 0.114 * tb;
        refLuma[i] = 0.299 * rr + 0.587 * rg + 0.114 * rb;
    }

    const double mse = sqErrSum / static_cast<double>(totalPixels * 3uz);
    const double rmse = std::sqrt(mse);
    const double psnrDb = (mse > 0.0) ? (10.0 * std::log10((255.0 * 255.0) / mse)) : 99.99;
    const double diffPixelPct = (static_cast<double>(diffPixels) / static_cast<double>(totalPixels)) * 100.0;

    constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
    constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);
    constexpr int kWin = 8;

    auto windowSsim = [&](int x0, int y0, int w, int h) -> double {
        const double n = static_cast<double>(w * h);
        double sumX = 0.0;
        double sumY = 0.0;
        for (int dy = 0; dy < h; ++dy) {
            const size_t row = static_cast<size_t>(y0 + dy) * static_cast<size_t>(width);
            for (int dx = 0; dx < w; ++dx) {
                const size_t idx = row + static_cast<size_t>(x0 + dx);
                sumX += testLuma[idx];
                sumY += refLuma[idx];
            }
        }
        const double muX = sumX / n;
        const double muY = sumY / n;

        double varX = 0.0;
        double varY = 0.0;
        double covXY = 0.0;
        for (int dy = 0; dy < h; ++dy) {
            const size_t row = static_cast<size_t>(y0 + dy) * static_cast<size_t>(width);
            for (int dx = 0; dx < w; ++dx) {
                const size_t idx = row + static_cast<size_t>(x0 + dx);
                const double dxVal = testLuma[idx] - muX;
                const double dyVal = refLuma[idx] - muY;
                varX += dxVal * dxVal;
                varY += dyVal * dyVal;
                covXY += dxVal * dyVal;
            }
        }
        const double denom = (n > 1.0) ? (n - 1.0) : 1.0;
        varX /= denom;
        varY /= denom;
        covXY /= denom;

        const double num = (2.0 * muX * muY + kC1) * (2.0 * covXY + kC2);
        const double den = (muX * muX + muY * muY + kC1) * (varX + varY + kC2);
        return num / den;
    };

    double ssimSum = 0.0;
    long long ssimWindows = 0;
    if (width >= kWin && height >= kWin) {
        for (int y = 0; y + kWin <= height; y += kWin) {
            for (int x = 0; x + kWin <= width; x += kWin) {
                ssimSum += windowSsim(x, y, kWin, kWin);
                ssimWindows++;
            }
        }
    } else {
        ssimSum = windowSsim(0, 0, width, height);
        ssimWindows = 1;
    }

    return ReferenceMetrics{
        .psnrDb = psnrDb,
        .ssim = ssimSum / static_cast<double>(ssimWindows),
        .rmse = rmse,
        .diffPixelPct = diffPixelPct,
    };
}

std::string formatLocalTimestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm localTm{};
#ifdef _WIN32
    localtime_s(&localTm, &now);
#else
    localtime_r(&now, &localTm);
#endif
    std::array<char, 32> buf{};
    if (std::strftime(buf.data(), buf.size(), "%Y-%m-%d %H:%M:%S", &localTm) == 0uz) {
        return {};
    }
    return std::string(buf.data());
}

std::string readTextFile(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool writeDiffHeatmapPng(const std::filesystem::path &diffPath, const unsigned char *testRgb,
                         const unsigned char *refRgb, int width, int height) {
    if (width <= 0 || height <= 0) {
        return false;
    }
    const size_t totalPixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<unsigned char> heatmap(totalPixels * 3uz);

    auto rampColor = [](double t) -> std::array<unsigned char, 3> {
        struct Stop {
            double pos;
            double r;
            double g;
            double b;
        };
        static constexpr std::array<Stop, 4> kStops{{
            {.pos = 0.00, .r = 30.0, .g = 41.0, .b = 59.0},
            {.pos = 0.35, .r = 219.0, .g = 39.0, .b = 119.0},
            {.pos = 0.72, .r = 249.0, .g = 115.0, .b = 22.0},
            {.pos = 1.00, .r = 254.0, .g = 249.0, .b = 195.0},
        }};

        for (size_t s = 0uz; s + 1uz < kStops.size(); ++s) {
            if (t <= kStops[s + 1uz].pos) {
                const double localT = (t - kStops[s].pos) / (kStops[s + 1uz].pos - kStops[s].pos);
                return {
                    static_cast<unsigned char>(
                        std::clamp(std::lround(std::lerp(kStops[s].r, kStops[s + 1uz].r, localT)), 0L, 255L)),
                    static_cast<unsigned char>(
                        std::clamp(std::lround(std::lerp(kStops[s].g, kStops[s + 1uz].g, localT)), 0L, 255L)),
                    static_cast<unsigned char>(
                        std::clamp(std::lround(std::lerp(kStops[s].b, kStops[s + 1uz].b, localT)), 0L, 255L)),
                };
            }
        }
        return {254, 249, 195};
    };

    for (size_t i = 0uz; i < totalPixels; ++i) {
        const size_t base = i * 3uz;
        const int dr = std::abs(static_cast<int>(testRgb[base + 0uz]) - static_cast<int>(refRgb[base + 0uz]));
        const int dg = std::abs(static_cast<int>(testRgb[base + 1uz]) - static_cast<int>(refRgb[base + 1uz]));
        const int db = std::abs(static_cast<int>(testRgb[base + 2uz]) - static_cast<int>(refRgb[base + 2uz]));
        const int maxDiff = std::max({dr, dg, db});

        if (maxDiff == 0) {
            const double rr = static_cast<double>(refRgb[base + 0uz]);
            const double rg = static_cast<double>(refRgb[base + 1uz]);
            const double rb = static_cast<double>(refRgb[base + 2uz]);
            const double refLuma = 0.299 * rr + 0.587 * rg + 0.114 * rb;
            const double baseVal = refLuma * 0.15;
            heatmap[base + 0uz] = static_cast<unsigned char>(std::clamp(std::lround(baseVal * 0.90), 0L, 255L));
            heatmap[base + 1uz] = static_cast<unsigned char>(std::clamp(std::lround(baseVal * 0.98), 0L, 255L));
            heatmap[base + 2uz] = static_cast<unsigned char>(std::clamp(std::lround(baseVal * 1.15), 0L, 255L));
        } else {
            const double normDiff = static_cast<double>(maxDiff) / 255.0;
            const double t = std::clamp(normDiff * 4.0, 0.0, 1.0);
            const auto rgb = rampColor(t);
            heatmap[base + 0uz] = rgb[0];
            heatmap[base + 1uz] = rgb[1];
            heatmap[base + 2uz] = rgb[2];
        }
    }

    stbi_flip_vertically_on_write(0);
    return stbi_write_png(diffPath.string().c_str(), width, height, 3, heatmap.data(), width * 3) != 0;
}

std::string buildUpdatedMetricsCsv(std::string_view existingContent, std::string_view testName,
                                   std::string_view csvRow) {
    std::map<std::string, std::string, std::less<>> rows;
    bool firstNonEmpty = true;
    bool schemaMatches = true;
    for (const auto lineRange : existingContent | std::views::split('\n')) {
        std::string_view line(lineRange);
        if (line.ends_with('\r')) {
            line.remove_suffix(1uz);
        }
        if (line.empty()) {
            continue;
        }
        if (firstNonEmpty) {
            firstNonEmpty = false;
            if (line != kMetricsCsvHeader) {
                schemaMatches = false;
                break;
            }
            continue;
        }
        if (line == kMetricsCsvHeader) {
            continue;
        }
        const size_t commaPos = line.find(',');
        if (commaPos == std::string_view::npos || commaPos == 0uz) {
            continue;
        }
        rows.insert_or_assign(std::string(line.substr(0uz, commaPos)), std::string(line));
    }

    if (!schemaMatches) {
        rows.clear();
    }

    rows.insert_or_assign(std::string(testName), std::string(csvRow));

    std::string result;
    result.append(kMetricsCsvHeader);
    result.push_back('\n');
    for (const auto &row : rows | std::views::values) {
        result.append(row);
        result.push_back('\n');
    }
    return result;
}

bool upsertMetricsRow(const std::filesystem::path &metricsPath, std::string_view testName, std::string_view csvRow) {
    std::error_code ec;
    if (metricsPath.has_parent_path()) {
        std::filesystem::create_directories(metricsPath.parent_path(), ec);
        if (ec) {
            std::println(stderr, "FAIL: Could not create metrics directory \"{}\": {}",
                         metricsPath.parent_path().string(), ec.message());
            return false;
        }
    }

#ifdef _WIN32
    HANDLE fileHandle =
        CreateFileA(metricsPath.string().c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                    nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fileHandle == INVALID_HANDLE_VALUE) {
        std::println(stderr, "FAIL: Could not open metrics file \"{}\" (error {})", metricsPath.string(),
                     GetLastError());
        return false;
    }

    OVERLAPPED overlapped;
    ZeroMemory(&overlapped, sizeof(overlapped));
    if (!LockFileEx(fileHandle, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &overlapped)) {
        std::println(stderr, "FAIL: Could not lock metrics file \"{}\" (error {})", metricsPath.string(),
                     GetLastError());
        CloseHandle(fileHandle);
        return false;
    }

    std::string existing;
    std::array<char, 4'096> buffer{};
    DWORD bytesRead = 0;
    bool readOk = true;
    while (true) {
        if (!ReadFile(fileHandle, buffer.data(), static_cast<DWORD>(buffer.size()), &bytesRead, nullptr)) {
            std::println(stderr, "FAIL: Could not read metrics file \"{}\" (error {})", metricsPath.string(),
                         GetLastError());
            readOk = false;
            break;
        }
        if (bytesRead == 0) {
            break;
        }
        existing.append(buffer.data(), bytesRead);
    }

    bool writeOk = false;
    if (readOk) {
        const std::string updated = buildUpdatedMetricsCsv(existing, testName, csvRow);
        LARGE_INTEGER zeroOffset;
        zeroOffset.QuadPart = 0;
        if (SetFilePointerEx(fileHandle, zeroOffset, nullptr, FILE_BEGIN) && SetEndOfFile(fileHandle)) {
            writeOk = true;
            size_t totalWritten = 0uz;
            while (totalWritten < updated.size()) {
                const DWORD chunkSize = static_cast<DWORD>(std::min(updated.size() - totalWritten, 65'536uz));
                DWORD bytesWritten = 0;
                if (!WriteFile(fileHandle, updated.data() + totalWritten, chunkSize, &bytesWritten, nullptr) ||
                    bytesWritten == 0) {
                    writeOk = false;
                    break;
                }
                totalWritten += bytesWritten;
            }
            if (writeOk) {
                FlushFileBuffers(fileHandle);
                const std::filesystem::path reportPath = metricsPath.parent_path() / "report.html";
                if (!writeHtmlReportFile(reportPath, updated)) {
                    writeOk = false;
                }
            }
        }
        if (!writeOk) {
            std::println(stderr, "FAIL: Could not write metrics/report file for \"{}\"", metricsPath.string());
        }
    }

    UnlockFileEx(fileHandle, 0, MAXDWORD, MAXDWORD, &overlapped);
    CloseHandle(fileHandle);
    return readOk && writeOk;
#else
    int fd = open(metricsPath.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd < 0) {
        std::println(stderr, "FAIL: Could not open metrics file \"{}\"", metricsPath.string());
        return false;
    }
    if (flock(fd, LOCK_EX) != 0) {
        std::println(stderr, "FAIL: Could not lock metrics file \"{}\"", metricsPath.string());
        close(fd);
        return false;
    }

    std::string existing;
    std::array<char, 4'096> buffer{};
    ssize_t bytesRead = 0;
    bool readOk = true;
    while ((bytesRead = read(fd, buffer.data(), buffer.size())) > 0) {
        existing.append(buffer.data(), static_cast<size_t>(bytesRead));
    }
    if (bytesRead < 0) {
        std::println(stderr, "FAIL: Could not read metrics file \"{}\"", metricsPath.string());
        readOk = false;
    }

    bool writeOk = false;
    if (readOk) {
        const std::string updated = buildUpdatedMetricsCsv(existing, testName, csvRow);
        if (lseek(fd, 0, SEEK_SET) == 0 && ftruncate(fd, 0) == 0) {
            writeOk = true;
            size_t totalWritten = 0uz;
            while (totalWritten < updated.size()) {
                ssize_t written = write(fd, updated.data() + totalWritten, updated.size() - totalWritten);
                if (written <= 0) {
                    writeOk = false;
                    break;
                }
                totalWritten += static_cast<size_t>(written);
            }
            if (writeOk) {
                fsync(fd);
                const std::filesystem::path reportPath = metricsPath.parent_path() / "report.html";
                if (!writeHtmlReportFile(reportPath, updated)) {
                    writeOk = false;
                }
            }
        }
        if (!writeOk) {
            std::println(stderr, "FAIL: Could not write metrics/report file for \"{}\"", metricsPath.string());
        }
    }

    flock(fd, LOCK_UN);
    close(fd);
    return readOk && writeOk;
#endif
}

} // namespace

int main(int argc, char **argv) {
    try {
        const auto args = std::span(argv, static_cast<size_t>(std::max(argc, 0)));
        if (args.size() >= 3uz && std::string_view(args[1]) == "--generate-report") {
            const std::filesystem::path csvPath = args[2];
            const std::filesystem::path reportPath =
                (args.size() >= 4uz) ? std::filesystem::path(args[3]) : (csvPath.parent_path() / "report.html");
            std::error_code ec;
            if (!std::filesystem::exists(csvPath, ec) || ec) {
                std::println(stderr, "FAIL: Metrics CSV file does not exist at \"{}\"", csvPath.string());
                return 1;
            }
            const std::string csvContent = readTextFile(csvPath);
            if (csvContent.empty()) {
                std::println(stderr, "FAIL: Metrics CSV file is empty or unreadable at \"{}\"", csvPath.string());
                return 1;
            }
            if (!writeHtmlReportFile(reportPath, csvContent)) {
                return 1;
            }
            std::println("Report written to {}", reportPath.string());
            return 0;
        }

        TestOptions opts;
        if (!parseArgs(args, opts)) {
            return 1;
        }

        std::error_code ec;
        if (opts.outputPath.has_parent_path()) {
            std::filesystem::create_directories(opts.outputPath.parent_path(), ec);
            if (ec) {
                std::println(stderr, "FAIL: Could not create output directory \"{}\": {}",
                             opts.outputPath.parent_path().string(), ec.message());
                return 1;
            }
        }

        if (std::filesystem::exists(opts.outputPath, ec)) {
            std::filesystem::remove(opts.outputPath, ec);
            if (ec) {
                std::println(stderr, "FAIL: Could not remove stale output file \"{}\": {}", opts.outputPath.string(),
                             ec.message());
                return 1;
            }
        }

        std::string capturedOutput;
        const int exitCode = runProcess(opts, capturedOutput);
        if (!capturedOutput.empty()) {
            std::print("{}", capturedOutput);
            if (!capturedOutput.ends_with('\n')) {
                std::println("");
            }
        }
        if (exitCode != 0) {
            std::println(stderr, "FAIL: Application exited with code {}", exitCode);
            return 1;
        }

        if (!std::filesystem::exists(opts.outputPath, ec) || ec) {
            std::println(stderr, "FAIL: Output image was not created at \"{}\"", opts.outputPath.string());
            return 1;
        }

        const auto fileSize = std::filesystem::file_size(opts.outputPath, ec);
        if (ec || fileSize == 0) {
            std::println(stderr, "FAIL: Output image is empty at \"{}\"", opts.outputPath.string());
            return 1;
        }

        int imgWidth = 0;
        int imgHeight = 0;
        int imgChannels = 0;
        std::unique_ptr<unsigned char, decltype(&stbi_image_free)> imgData(
            stbi_load(opts.outputPath.string().c_str(), &imgWidth, &imgHeight, &imgChannels, 3), &stbi_image_free);
        if (!imgData || imgWidth <= 0 || imgHeight <= 0) {
            std::println(stderr, "FAIL: stb_image failed to decode \"{}\"", opts.outputPath.string());
            return 1;
        }

        if (opts.expectedWidth > 0 && opts.expectedHeight > 0) {
            if (imgWidth != opts.expectedWidth || imgHeight != opts.expectedHeight || imgChannels != 3) {
                std::println(stderr, "FAIL: Unexpected image dimensions/channels: got {}x{}x{}, expected {}x{}x3",
                             imgWidth, imgHeight, imgChannels, opts.expectedWidth, opts.expectedHeight);
                return 1;
            }
        } else if (imgWidth < 640 || imgHeight < 480 || imgChannels != 3) {
            std::println(stderr, "FAIL: Unexpected image dimensions/channels: {}x{}x{}", imgWidth, imgHeight,
                         imgChannels);
            return 1;
        }

        const size_t totalPixels = static_cast<size_t>(imgWidth) * static_cast<size_t>(imgHeight);
        std::vector<unsigned char> gray(totalPixels);
        const unsigned char *rgb = imgData.get();
        double sumVal = 0.0;
        double minVal = 255.0;
        double maxVal = 0.0;

        for (size_t i = 0uz; i < totalPixels; i++) {
            const double r = static_cast<double>(rgb[i * 3uz + 0uz]);
            const double g = static_cast<double>(rgb[i * 3uz + 1uz]);
            const double b = static_cast<double>(rgb[i * 3uz + 2uz]);
            const long luma = std::clamp(std::lround(0.299 * r + 0.587 * g + 0.114 * b), 0L, 255L);
            const auto value = static_cast<unsigned char>(luma);
            gray[i] = value;
            const double dv = static_cast<double>(value);
            sumVal += dv;
            minVal = std::min(minVal, dv);
            maxVal = std::max(maxVal, dv);
        }

        const double meanVal = sumVal / static_cast<double>(totalPixels);
        double varianceSum = 0.0;
        for (unsigned char px : gray) {
            const double diff = static_cast<double>(px) - meanVal;
            varianceSum += diff * diff;
        }
        const double stddevVal = std::sqrt(varianceSum / static_cast<double>(totalPixels));

        const double darkThreshold = meanVal - 0.5 * stddevVal;
        const double litThreshold = meanVal + 0.5 * stddevVal;

        long long darkPixels = 0;
        long long litPixels = 0;

        for (unsigned char px : gray) {
            const double value = static_cast<double>(px);
            if (value < darkThreshold) {
                darkPixels++;
            }
            if (value > litThreshold) {
                litPixels++;
            }
        }

        const double darkRatio = static_cast<double>(darkPixels) / static_cast<double>(totalPixels);
        const double litRatio = static_cast<double>(litPixels) / static_cast<double>(totalPixels);

        std::println("Output: {} ({}x{}, {} bytes) | mean={} stddev={} min={} max={} darkRatio={}% litRatio={}%",
                     opts.outputPath.string(), imgWidth, imgHeight, fileSize, meanVal, stddevVal, minVal, maxVal,
                     darkRatio * 100.0, litRatio * 100.0);

        if (stddevVal < 5.0) {
            std::println(stderr, "FAIL: Rendered frame appears flat/blank (stddev < 5.0)");
            return 1;
        }

        if ((maxVal - minVal) < 30.0) {
            std::println(stderr,
                         "FAIL: Insufficient dynamic range between lit and shadowed regions (max - min < 30.0)");
            return 1;
        }

        if (meanVal <= 5.0 || meanVal >= 250.0) {
            std::println(stderr, "FAIL: Frame mean intensity is out of range (all-black or all-white)");
            return 1;
        }

        if (darkRatio < 0.005 || litRatio < 0.005) {
            std::println(stderr,
                         "FAIL: Insufficient contrast distribution (dark and lit regions must each be >= 0.5%)");
            return 1;
        }

        std::println("PASS: Valid non-blank shadow render confirmed.");

        std::optional<ReferenceMetrics> refMetrics;
        std::string diffFilename;
        bool refPassed = true;
        if (!opts.referencePath.empty()) {
            if (!std::filesystem::exists(opts.referencePath, ec) || ec) {
                std::println(stderr, "FAIL: Reference image does not exist at \"{}\"", opts.referencePath.string());
                return 1;
            }
            int refWidth = 0;
            int refHeight = 0;
            int refChannels = 0;
            std::unique_ptr<unsigned char, decltype(&stbi_image_free)> refData(
                stbi_load(opts.referencePath.string().c_str(), &refWidth, &refHeight, &refChannels, 3),
                &stbi_image_free);
            if (!refData || refWidth <= 0 || refHeight <= 0) {
                std::println(stderr, "FAIL: stb_image failed to decode reference image \"{}\"",
                             opts.referencePath.string());
                return 1;
            }
            if (refWidth != imgWidth || refHeight != imgHeight || refChannels != 3) {
                std::println(stderr,
                             "FAIL: Reference image dimensions/channels mismatch: got {}x{}x{}, expected {}x{}x3",
                             refWidth, refHeight, refChannels, imgWidth, imgHeight);
                return 1;
            }
            refMetrics = computeReferenceMetrics(rgb, refData.get(), imgWidth, imgHeight);
            diffFilename = "diff_" + opts.outputPath.filename().string();
            const std::filesystem::path diffPath = opts.outputPath.parent_path() / diffFilename;
            if (!writeDiffHeatmapPng(diffPath, rgb, refData.get(), imgWidth, imgHeight)) {
                std::println(stderr, "FAIL: Could not write error heatmap to \"{}\"", diffPath.string());
                return 1;
            }
            std::println("Ref ({}): PSNR={:.2f} dB SSIM={:.5f} RMSE={:.3f} diffPixels(>5)={:.3f}% | heatmap={}",
                         opts.referencePath.filename().string(), refMetrics->psnrDb, refMetrics->ssim, refMetrics->rmse,
                         refMetrics->diffPixelPct, diffPath.filename().string());
            if (opts.minPsnrDb && refMetrics->psnrDb < *opts.minPsnrDb) {
                refPassed = false;
            }
            if (opts.minSsim && refMetrics->ssim < *opts.minSsim) {
                refPassed = false;
            }
        }

        const std::optional<PerfMetrics> perf = parsePerfMetrics(capturedOutput);
        const std::optional<double> effectiveBudgetMs =
            opts.maxFrameMs.and_then([&](double maxMs) -> std::optional<double> {
                return opts.perfScale > 0.0 ? std::optional<double>{maxMs * opts.perfScale} : std::nullopt;
            });
        const bool checkPerf = effectiveBudgetMs.has_value();
        const bool perfPassed = !checkPerf || (perf.has_value() && perf->medianFrameMs <= *effectiveBudgetMs);
        const bool overallPassed = refPassed && perfPassed;

        if (!opts.metricsFile.empty() && perf) {
            const std::string effectiveTestName =
                !opts.testName.empty() ? opts.testName : opts.outputPath.stem().string();
            const std::string budgetStr =
                effectiveBudgetMs.transform([](double ms) { return std::format("{:.3f}", ms); }).value_or("disabled");
            const std::string psnrStr =
                refMetrics.transform([](const ReferenceMetrics &m) { return std::format("{:.2f}", m.psnrDb); })
                    .value_or("");
            const std::string ssimStr =
                refMetrics.transform([](const ReferenceMetrics &m) { return std::format("{:.5f}", m.ssim); })
                    .value_or("");
            const std::string rmseStr =
                refMetrics.transform([](const ReferenceMetrics &m) { return std::format("{:.3f}", m.rmse); })
                    .value_or("");
            const std::string diffStr =
                refMetrics.transform([](const ReferenceMetrics &m) { return std::format("{:.3f}", m.diffPixelPct); })
                    .value_or("");
            const std::string effectiveCategory =
                !opts.category.empty()
                    ? opts.category
                    : (!opts.referencePath.empty() ? std::string("HardShadow") : std::string("SoftShadow"));
            auto makeRelPath = [&](const std::filesystem::path &p) -> std::string {
                if (p.empty()) {
                    return {};
                }
                std::error_code relEc;
                const std::filesystem::path rel = std::filesystem::relative(p, opts.metricsFile.parent_path(), relEc);
                if (!relEc && !rel.empty()) {
                    return rel.generic_string();
                }
                return p.filename().generic_string();
            };
            const std::string outputRel = makeRelPath(opts.outputPath);
            const std::string refRel = makeRelPath(opts.referencePath);
            const std::string diffRel =
                diffFilename.empty() ? std::string{} : makeRelPath(opts.outputPath.parent_path() / diffFilename);
            const std::string timestamp = formatLocalTimestamp();
            const std::string row = std::format(
                "{},{},{},{},{},{},{},{:.3f},{:.3f},{:.3f},{:.3f},{:.2f},{},{:.2f},{:.2f},{},{},{},{},{},{},"
                "{},{},{},{:.3f},{:.3f},{:.3f}",
                effectiveTestName, opts.technique, effectiveCategory, opts.sceneConfig, imgWidth, imgHeight,
                perf->frames, perf->medianFrameMs, perf->avgFrameMs, perf->minFrameMs, perf->maxFrameMs, perf->fps,
                budgetStr, meanVal, stddevVal, refRel, psnrStr, ssimStr, rmseStr, diffStr, diffRel,
                (overallPassed ? "PASS" : "FAIL"), timestamp, opts.outputPath.empty() ? std::string{} : outputRel,
                perf->preprocessMs, perf->shadowPrepMs, perf->renderMs);

            if (!upsertMetricsRow(opts.metricsFile, effectiveTestName, row)) {
                return 1;
            }
            std::println("Metrics written to {} (report updated at {})", opts.metricsFile.string(),
                         (opts.metricsFile.parent_path() / "report.html").string());
        }

        if (refMetrics && (opts.minPsnrDb || opts.minSsim)) {
            if (!refPassed) {
                if (opts.minPsnrDb && refMetrics->psnrDb < *opts.minPsnrDb) {
                    std::println(stderr,
                                 "FAIL: Visual quality regression vs reference (PSNR {:.2f} dB < min {:.2f} dB).",
                                 refMetrics->psnrDb, *opts.minPsnrDb);
                }
                if (opts.minSsim && refMetrics->ssim < *opts.minSsim) {
                    std::println(stderr, "FAIL: Visual quality regression vs reference (SSIM {:.5f} < min {:.5f}).",
                                 refMetrics->ssim, *opts.minSsim);
                }
                return 1;
            }
            std::println("PASS: Visual quality vs reference within thresholds.");
        }

        if (checkPerf) {
            if (!perf) {
                std::println(stderr, "FAIL: Missing PERF timing metrics in application output.");
                return 1;
            }
            std::println("Perf: medianFrameMs={} avgFrameMs={} minFrameMs={} maxFrameMs={} fps={} "
                         "(pre={} ms, shadowPrep={} ms, render={} ms, warmup={}, budget <= {} ms)",
                         perf->medianFrameMs, perf->avgFrameMs, perf->minFrameMs, perf->maxFrameMs, perf->fps,
                         perf->preprocessMs, perf->shadowPrepMs, perf->renderMs, perf->warmupFrames,
                         *effectiveBudgetMs);
            if (!perfPassed) {
                std::println(stderr, "FAIL: Performance regression detected (medianFrameMs {} ms > budget {} ms).",
                             perf->medianFrameMs, *effectiveBudgetMs);
                return 1;
            }
            std::println("PASS: Performance within budget ({} ms <= {} ms).", perf->medianFrameMs, *effectiveBudgetMs);
        } else if (perf) {
            std::println("Perf: medianFrameMs={} avgFrameMs={} minFrameMs={} maxFrameMs={} fps={} "
                         "(pre={} ms, shadowPrep={} ms, render={} ms, warmup={}, budget check disabled)",
                         perf->medianFrameMs, perf->avgFrameMs, perf->minFrameMs, perf->maxFrameMs, perf->fps,
                         perf->preprocessMs, perf->shadowPrepMs, perf->renderMs, perf->warmupFrames);
        }

        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: Unhandled exception: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "FAIL: Unknown unhandled exception\n");
        return 1;
    }
}
