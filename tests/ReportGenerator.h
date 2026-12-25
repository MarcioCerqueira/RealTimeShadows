#ifndef REPORT_GENERATOR_H
#define REPORT_GENERATOR_H

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

inline constexpr std::string_view kMetricsCsvHeader =
    "test_name,technique,category,scene,width,height,frames,median_frame_ms,avg_frame_ms,min_frame_ms,max_frame_ms,fps,"
    "budget_ms,mean_luma,stddev_luma,reference_image,psnr_db,ssim,rmse,diff_pixel_pct,diff_image,status,updated_at,"
    "output_image,preprocess_ms,shadow_prep_ms,render_ms";

struct ReportRow {
    std::string testName;
    std::string technique;
    std::string category;
    std::string scene;
    int width = 0;
    int height = 0;
    int frames = 0;
    double medianFrameMs = 0.0;
    double avgFrameMs = 0.0;
    double minFrameMs = 0.0;
    double maxFrameMs = 0.0;
    double fps = 0.0;
    std::string budgetMs;
    double meanLuma = 0.0;
    double stddevLuma = 0.0;
    std::string referenceImage;
    std::optional<double> psnrDb;
    std::optional<double> ssim;
    std::optional<double> rmse;
    std::optional<double> diffPixelPct;
    std::string diffImage;
    std::string status;
    std::string updatedAt;
    std::string outputImage;
    double preprocessMs = 0.0;
    double shadowPrepMs = 0.0;
    double renderMs = 0.0;
};

[[nodiscard]] std::vector<ReportRow> parseMetricsCsv(std::string_view csvContent);
[[nodiscard]] std::string generateHtmlReport(std::span<const ReportRow> rows);
[[nodiscard]] bool writeHtmlReportFile(const std::filesystem::path &reportPath, std::string_view csvContent);

#endif
