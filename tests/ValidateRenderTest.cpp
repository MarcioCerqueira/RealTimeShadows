#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    std::string testName;
    std::filesystem::path metricsFile;
    std::string technique;
    int frames = 0;
    int expectedWidth = 0;
    int expectedHeight = 0;
    bool offscreen = false;
    std::optional<double> maxFrameMs;
    double perfScale = 1.0;
};

struct PerfMetrics {
    int frames = 0;
    double medianFrameMs = 0.0;
    double avgFrameMs = 0.0;
    double minFrameMs = 0.0;
    double maxFrameMs = 0.0;
    double fps = 0.0;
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
                 " [--technique <name>] [--frames <N>] [--width <W>] [--height <H>] [--offscreen]"
                 " [--max-frame-ms <ms>] [--perf-scale <scale>]"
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
                    "PERF: frames=%d medianFrameMs=%lf avgFrameMs=%lf minFrameMs=%lf maxFrameMs=%lf fps=%lf",
                    &metrics.frames, &metrics.medianFrameMs, &metrics.avgFrameMs, &metrics.minFrameMs,
                    &metrics.maxFrameMs, &metrics.fps);
                parsed == 6) {
                result = metrics;
            }
        }
    }
    return result;
}

std::string buildUpdatedMetricsCsv(std::string_view existingContent, std::string_view testName,
                                   std::string_view csvRow) {
    static constexpr std::string_view kHeader =
        "test_name,technique,width,height,frames,median_frame_ms,avg_frame_ms,min_frame_ms,"
        "max_frame_ms,fps,budget_ms,status,output_image";

    std::map<std::string, std::string, std::less<>> rows;
    for (const auto lineRange : existingContent | std::views::split('\n')) {
        std::string_view line(lineRange);
        if (line.ends_with('\r')) {
            line.remove_suffix(1uz);
        }
        if (line.empty() || line.starts_with("test_name,")) {
            continue;
        }
        const size_t commaPos = line.find(',');
        if (commaPos == std::string_view::npos || commaPos == 0uz) {
            continue;
        }
        rows.insert_or_assign(std::string(line.substr(0uz, commaPos)), std::string(line));
    }

    rows.insert_or_assign(std::string(testName), std::string(csvRow));

    std::string result;
    result.append(kHeader);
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
            }
        }
        if (!writeOk) {
            std::println(stderr, "FAIL: Could not write metrics file \"{}\" (error {})", metricsPath.string(),
                         GetLastError());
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
            }
        }
        if (!writeOk) {
            std::println(stderr, "FAIL: Could not write metrics file \"{}\"", metricsPath.string());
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
        TestOptions opts;
        if (!parseArgs(std::span(argv, static_cast<size_t>(std::max(argc, 0))), opts)) {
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

        const std::optional<PerfMetrics> perf = parsePerfMetrics(capturedOutput);
        const std::optional<double> effectiveBudgetMs =
            opts.maxFrameMs.and_then([&](double maxMs) -> std::optional<double> {
                return opts.perfScale > 0.0 ? std::optional<double>{maxMs * opts.perfScale} : std::nullopt;
            });
        const bool checkPerf = effectiveBudgetMs.has_value();
        const bool perfPassed = !checkPerf || (perf.has_value() && perf->medianFrameMs <= *effectiveBudgetMs);

        if (!opts.metricsFile.empty() && perf) {
            const std::string effectiveTestName =
                !opts.testName.empty() ? opts.testName : opts.outputPath.stem().string();
            const std::string budgetStr =
                effectiveBudgetMs.transform([](double ms) { return std::format("{:.3f}", ms); }).value_or("disabled");
            const std::string row =
                std::format("{},{},{},{},{},{:.3f},{:.3f},{:.3f},{:.3f},{:.2f},{},{},{}", effectiveTestName,
                            opts.technique, imgWidth, imgHeight, perf->frames, perf->medianFrameMs, perf->avgFrameMs,
                            perf->minFrameMs, perf->maxFrameMs, perf->fps, budgetStr, (perfPassed ? "PASS" : "FAIL"),
                            opts.outputPath.filename().string());

            if (!upsertMetricsRow(opts.metricsFile, effectiveTestName, row)) {
                return 1;
            }
            std::println("Metrics written to {}", opts.metricsFile.string());
        }

        if (checkPerf) {
            if (!perf) {
                std::println(stderr, "FAIL: Missing PERF timing metrics in application output.");
                return 1;
            }
            std::println("Perf: medianFrameMs={} avgFrameMs={} minFrameMs={} maxFrameMs={} fps={} (budget <= {} ms)",
                         perf->medianFrameMs, perf->avgFrameMs, perf->minFrameMs, perf->maxFrameMs, perf->fps,
                         *effectiveBudgetMs);
            if (!perfPassed) {
                std::println(stderr, "FAIL: Performance regression detected (medianFrameMs {} ms > budget {} ms).",
                             perf->medianFrameMs, *effectiveBudgetMs);
                return 1;
            }
            std::println("PASS: Performance within budget ({} ms <= {} ms).", perf->medianFrameMs, *effectiveBudgetMs);
        } else if (perf) {
            std::println("Perf: medianFrameMs={} avgFrameMs={} minFrameMs={} maxFrameMs={} fps={} (budget check "
                         "disabled)",
                         perf->medianFrameMs, perf->avgFrameMs, perf->minFrameMs, perf->maxFrameMs, perf->fps);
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
