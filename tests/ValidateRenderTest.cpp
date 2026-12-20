#include <opencv2/opencv.hpp>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

#ifdef _WIN32
std::string quoteWindowsArg(const std::string& arg) {
    std::string quoted;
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

int runProcess(const std::string& executable,
               const std::string& sceneConfig,
               const std::string& outputImage) {
#ifdef _WIN32
    std::string cmdLine = quoteWindowsArg(executable) + " "
                        + quoteWindowsArg(sceneConfig) + " --output "
                        + quoteWindowsArg(outputImage);

    STARTUPINFOA si;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);

    PROCESS_INFORMATION pi;
    ZeroMemory(&pi, sizeof(pi));

    std::vector<char> mutableCmd(cmdLine.begin(), cmdLine.end());
    mutableCmd.push_back('\0');

    if (!CreateProcessA(nullptr, mutableCmd.data(), nullptr, nullptr, FALSE, 0,
                        nullptr, nullptr, &si, &pi)) {
        std::cerr << "FAIL: CreateProcessA failed with error " << GetLastError()
                  << " for command: " << cmdLine << "\n";
        return -1;
    }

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
    pid_t pid = fork();
    if (pid < 0) {
        std::cerr << "FAIL: fork() failed\n";
        return -1;
    }

    if (pid == 0) {
        std::vector<char*> args;
        args.push_back(const_cast<char*>(executable.c_str()));
        args.push_back(const_cast<char*>(sceneConfig.c_str()));
        args.push_back(const_cast<char*>("--output"));
        args.push_back(const_cast<char*>(outputImage.c_str()));
        args.push_back(nullptr);
        execv(executable.c_str(), args.data());
        _exit(127);
    }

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

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <app_executable> <scene_config> <output_image_path>\n";
        return 1;
    }

    const std::string appExecutable = argv[1];
    const std::string sceneConfig = argv[2];
    const std::filesystem::path outputPath = argv[3];

    std::error_code ec;
    if (outputPath.has_parent_path()) {
        std::filesystem::create_directories(outputPath.parent_path(), ec);
        if (ec) {
            std::cerr << "FAIL: Could not create output directory \""
                      << outputPath.parent_path().string() << "\": " << ec.message() << "\n";
            return 1;
        }
    }

    if (std::filesystem::exists(outputPath, ec)) {
        std::filesystem::remove(outputPath, ec);
        if (ec) {
            std::cerr << "FAIL: Could not remove stale output file \""
                      << outputPath.string() << "\": " << ec.message() << "\n";
            return 1;
        }
    }

    const int exitCode = runProcess(appExecutable, sceneConfig, outputPath.string());
    if (exitCode != 0) {
        std::cerr << "FAIL: Application exited with code " << exitCode << "\n";
        return 1;
    }

    if (!std::filesystem::exists(outputPath, ec) || ec) {
        std::cerr << "FAIL: Output image was not created at \""
                  << outputPath.string() << "\"\n";
        return 1;
    }

    const auto fileSize = std::filesystem::file_size(outputPath, ec);
    if (ec || fileSize == 0) {
        std::cerr << "FAIL: Output image is empty at \""
                  << outputPath.string() << "\"\n";
        return 1;
    }

    cv::Mat img = cv::imread(outputPath.string(), cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "FAIL: OpenCV failed to decode \"" << outputPath.string() << "\"\n";
        return 1;
    }

    if (img.cols < 640 || img.rows < 480 || img.channels() != 3) {
        std::cerr << "FAIL: Unexpected image dimensions/channels: "
                  << img.cols << "x" << img.rows << "x" << img.channels() << "\n";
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

    std::cout << "Output: " << outputPath.string()
              << " (" << img.cols << "x" << img.rows << ", " << fileSize << " bytes)"
              << " | mean=" << meanVal
              << " stddev=" << stddevVal
              << " min=" << minVal
              << " max=" << maxVal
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
    return 0;
}
