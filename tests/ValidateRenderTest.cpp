#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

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
    std::cerr << "Usage: " << progName << " <app_executable> <scene_config> <output_image_path>"
              << " [--technique <name>] [--frames <N>] [--width <W>] [--height <H>] [--offscreen]"
              << " [--max-frame-ms <ms>] [--perf-scale <scale>]"
              << " [--test-name <name>] [--metrics-file <path>]\n";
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
                std::cerr << std::format("FAIL: Invalid {} value: {}\n", flag, rawValue);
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
            std::cerr << std::format("FAIL: Unknown or incomplete option: {}\n", arg);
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
        std::cerr << "FAIL: CreatePipe failed with error " << GetLastError() << "\n";
        return -1;
    }

    if (!SetHandleInformation(readPipe, HANDLE_FLAG_INHERIT, 0)) {
        std::cerr << "FAIL: SetHandleInformation failed with error " << GetLastError() << "\n";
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

    std::vector<char> mutableCmd(std::cbegin(cmdLine), std::cend(cmdLine));
    mutableCmd.push_back('\0');

    if (!CreateProcessA(nullptr, mutableCmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        std::cerr << "FAIL: CreateProcessA failed with error " << GetLastError() << " for command: " << cmdLine << "\n";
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
        std::cerr << "FAIL: GetExitCodeProcess failed with error " << GetLastError() << "\n";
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
        std::cerr << "FAIL: pipe() failed\n";
        return -1;
    }

    pid_t pid = fork();
    if (pid < 0) {
        std::cerr << "FAIL: fork() failed\n";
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
        std::cerr << "FAIL: waitpid() failed\n";
        return -1;
    }

    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    return -1;
#endif
}

std::optional<PerfMetrics> parsePerfMetrics(const std::string &output) {
    std::optional<PerfMetrics> result;
    std::istringstream iss(output);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.starts_with("PERF:")) {
            PerfMetrics metrics;
            if (const int parsed = std::sscanf(
                    line.c_str(),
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
    std::istringstream iss{std::string(existingContent)};
    std::string line;
    while (std::getline(iss, line)) {
        if (line.ends_with('\r')) {
            line.pop_back();
        }
        if (line.empty() || line.starts_with("test_name,")) {
            continue;
        }
        const size_t commaPos = line.find(',');
        if (commaPos == std::string::npos || commaPos == 0) {
            continue;
        }
        rows.insert_or_assign(line.substr(0, commaPos), line);
    }

    rows.insert_or_assign(std::string(testName), std::string(csvRow));

    std::ostringstream oss;
    oss << kHeader << "\n";
    for ([[maybe_unused]] const auto &[name, row] : rows) {
        oss << row << "\n";
    }
    return oss.str();
}

bool upsertMetricsRow(const std::filesystem::path &metricsPath, std::string_view testName, std::string_view csvRow) {
    std::error_code ec;
    if (metricsPath.has_parent_path()) {
        std::filesystem::create_directories(metricsPath.parent_path(), ec);
        if (ec) {
            std::cerr << "FAIL: Could not create metrics directory \"" << metricsPath.parent_path().string()
                      << "\": " << ec.message() << "\n";
            return false;
        }
    }

#ifdef _WIN32
    HANDLE fileHandle =
        CreateFileA(metricsPath.string().c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                    nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fileHandle == INVALID_HANDLE_VALUE) {
        std::cerr << "FAIL: Could not open metrics file \"" << metricsPath.string() << "\" (error " << GetLastError()
                  << ")\n";
        return false;
    }

    OVERLAPPED overlapped;
    ZeroMemory(&overlapped, sizeof(overlapped));
    if (!LockFileEx(fileHandle, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &overlapped)) {
        std::cerr << "FAIL: Could not lock metrics file \"" << metricsPath.string() << "\" (error " << GetLastError()
                  << ")\n";
        CloseHandle(fileHandle);
        return false;
    }

    std::string existing;
    std::array<char, 4'096> buffer{};
    DWORD bytesRead = 0;
    bool readOk = true;
    while (true) {
        if (!ReadFile(fileHandle, buffer.data(), static_cast<DWORD>(buffer.size()), &bytesRead, nullptr)) {
            std::cerr << "FAIL: Could not read metrics file \"" << metricsPath.string() << "\" (error "
                      << GetLastError() << ")\n";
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
            size_t totalWritten = 0;
            while (totalWritten < updated.size()) {
                const DWORD chunkSize = static_cast<DWORD>(std::min<size_t>(updated.size() - totalWritten, 65'536));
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
            std::cerr << "FAIL: Could not write metrics file \"" << metricsPath.string() << "\" (error "
                      << GetLastError() << ")\n";
        }
    }

    UnlockFileEx(fileHandle, 0, MAXDWORD, MAXDWORD, &overlapped);
    CloseHandle(fileHandle);
    return readOk && writeOk;
#else
    int fd = open(metricsPath.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd < 0) {
        std::cerr << "FAIL: Could not open metrics file \"" << metricsPath.string() << "\"\n";
        return false;
    }
    if (flock(fd, LOCK_EX) != 0) {
        std::cerr << "FAIL: Could not lock metrics file \"" << metricsPath.string() << "\"\n";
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
        std::cerr << "FAIL: Could not read metrics file \"" << metricsPath.string() << "\"\n";
        readOk = false;
    }

    bool writeOk = false;
    if (readOk) {
        const std::string updated = buildUpdatedMetricsCsv(existing, testName, csvRow);
        if (lseek(fd, 0, SEEK_SET) == 0 && ftruncate(fd, 0) == 0) {
            writeOk = true;
            size_t totalWritten = 0;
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
            std::cerr << "FAIL: Could not write metrics file \"" << metricsPath.string() << "\"\n";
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
                std::cerr << "FAIL: Could not create output directory \"" << opts.outputPath.parent_path().string()
                          << "\": " << ec.message() << "\n";
                return 1;
            }
        }

        if (std::filesystem::exists(opts.outputPath, ec)) {
            std::filesystem::remove(opts.outputPath, ec);
            if (ec) {
                std::cerr << "FAIL: Could not remove stale output file \"" << opts.outputPath.string()
                          << "\": " << ec.message() << "\n";
                return 1;
            }
        }

        std::string capturedOutput;
        const int exitCode = runProcess(opts, capturedOutput);
        if (!capturedOutput.empty()) {
            std::cout << capturedOutput;
            if (!capturedOutput.ends_with('\n')) {
                std::cout << "\n";
            }
        }
        if (exitCode != 0) {
            std::cerr << "FAIL: Application exited with code " << exitCode << "\n";
            return 1;
        }

        if (!std::filesystem::exists(opts.outputPath, ec) || ec) {
            std::cerr << "FAIL: Output image was not created at \"" << opts.outputPath.string() << "\"\n";
            return 1;
        }

        const auto fileSize = std::filesystem::file_size(opts.outputPath, ec);
        if (ec || fileSize == 0) {
            std::cerr << "FAIL: Output image is empty at \"" << opts.outputPath.string() << "\"\n";
            return 1;
        }

        cv::Mat img = cv::imread(opts.outputPath.string(), cv::IMREAD_COLOR);
        if (img.empty()) {
            std::cerr << "FAIL: OpenCV failed to decode \"" << opts.outputPath.string() << "\"\n";
            return 1;
        }

        if (opts.expectedWidth > 0 && opts.expectedHeight > 0) {
            if (img.cols != opts.expectedWidth || img.rows != opts.expectedHeight || img.channels() != 3) {
                std::cerr << "FAIL: Unexpected image dimensions/channels: got " << img.cols << "x" << img.rows << "x"
                          << img.channels() << ", expected " << opts.expectedWidth << "x" << opts.expectedHeight
                          << "x3\n";
                return 1;
            }
        } else if (img.cols < 640 || img.rows < 480 || img.channels() != 3) {
            std::cerr << "FAIL: Unexpected image dimensions/channels: " << img.cols << "x" << img.rows << "x"
                      << img.channels() << "\n";
            return 1;
        }

        cv::Mat gray;
#if defined(CV_MAJOR_VERSION) && CV_MAJOR_VERSION < 3
        cv::cvtColor(img, gray, CV_BGR2GRAY);
#else
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
#endif

        cv::Scalar meanScalar, stddevScalar;
        cv::meanStdDev(gray, meanScalar, stddevScalar);
        const double meanVal = meanScalar[0];
        const double stddevVal = stddevScalar[0];

        double minVal = 0.0;
        double maxVal = 0.0;
        cv::minMaxLoc(gray, &minVal, &maxVal);

        const double darkThreshold = meanVal - 0.5 * stddevVal;
        const double litThreshold = meanVal + 0.5 * stddevVal;

        const long long totalPixels = static_cast<long long>(gray.rows) * gray.cols;
        long long darkPixels = 0;
        long long litPixels = 0;

        for (int y = 0; y < gray.rows; y++) {
            for (int x = 0; x < gray.cols; x++) {
                const double value = static_cast<double>(gray.at<unsigned char>(y, x));
                if (value < darkThreshold) {
                    darkPixels++;
                }
                if (value > litThreshold) {
                    litPixels++;
                }
            }
        }

        const double darkRatio = static_cast<double>(darkPixels) / static_cast<double>(totalPixels);
        const double litRatio = static_cast<double>(litPixels) / static_cast<double>(totalPixels);

        std::cout << "Output: " << opts.outputPath.string() << " (" << img.cols << "x" << img.rows << ", " << fileSize
                  << " bytes)"
                  << " | mean=" << meanVal << " stddev=" << stddevVal << " min=" << minVal << " max=" << maxVal
                  << " darkRatio=" << (darkRatio * 100.0) << "%"
                  << " litRatio=" << (litRatio * 100.0) << "%\n";

        if (stddevVal < 5.0) {
            std::cerr << "FAIL: Rendered frame appears flat/blank (stddev < 5.0)\n";
            return 1;
        }

        if ((maxVal - minVal) < 30.0) {
            std::cerr << "FAIL: Insufficient dynamic range between lit and shadowed regions (max - min < 30.0)\n";
            return 1;
        }

        if (meanVal <= 5.0 || meanVal >= 250.0) {
            std::cerr << "FAIL: Frame mean intensity is out of range (all-black or all-white)\n";
            return 1;
        }

        if (darkRatio < 0.005 || litRatio < 0.005) {
            std::cerr << "FAIL: Insufficient contrast distribution (dark and lit regions must each be >= 0.5%)\n";
            return 1;
        }

        std::cout << "PASS: Valid non-blank shadow render confirmed.\n";

        const std::optional<PerfMetrics> perf = parsePerfMetrics(capturedOutput);
        const bool checkPerf = opts.maxFrameMs.has_value() && opts.perfScale > 0.0;
        const double effectiveBudgetMs = checkPerf ? (*opts.maxFrameMs * opts.perfScale) : 0.0;
        const bool perfPassed = !checkPerf || (perf.has_value() && perf->medianFrameMs <= effectiveBudgetMs);

        if (!opts.metricsFile.empty() && perf) {
            const std::string effectiveTestName =
                !opts.testName.empty() ? opts.testName : opts.outputPath.stem().string();
            const std::string budgetStr = checkPerf ? std::format("{:.3f}", effectiveBudgetMs) : "disabled";
            const std::string row =
                std::format("{},{},{},{},{},{:.3f},{:.3f},{:.3f},{:.3f},{:.2f},{},{},{}", effectiveTestName,
                            opts.technique, img.cols, img.rows, perf->frames, perf->medianFrameMs, perf->avgFrameMs,
                            perf->minFrameMs, perf->maxFrameMs, perf->fps, budgetStr, (perfPassed ? "PASS" : "FAIL"),
                            opts.outputPath.filename().string());

            if (!upsertMetricsRow(opts.metricsFile, effectiveTestName, row)) {
                return 1;
            }
            std::cout << "Metrics written to " << opts.metricsFile.string() << "\n";
        }

        if (checkPerf) {
            if (!perf) {
                std::cerr << "FAIL: Missing PERF timing metrics in application output.\n";
                return 1;
            }
            std::cout << "Perf: medianFrameMs=" << perf->medianFrameMs << " avgFrameMs=" << perf->avgFrameMs
                      << " minFrameMs=" << perf->minFrameMs << " maxFrameMs=" << perf->maxFrameMs
                      << " fps=" << perf->fps << " (budget <= " << effectiveBudgetMs << " ms)\n";
            if (!perfPassed) {
                std::cerr << "FAIL: Performance regression detected (medianFrameMs " << perf->medianFrameMs
                          << " ms > budget " << effectiveBudgetMs << " ms).\n";
                return 1;
            }
            std::cout << "PASS: Performance within budget (" << perf->medianFrameMs << " ms <= " << effectiveBudgetMs
                      << " ms).\n";
        } else if (perf) {
            std::cout << "Perf: medianFrameMs=" << perf->medianFrameMs << " avgFrameMs=" << perf->avgFrameMs
                      << " minFrameMs=" << perf->minFrameMs << " maxFrameMs=" << perf->maxFrameMs
                      << " fps=" << perf->fps << " (budget check disabled)\n";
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
