#include "ReportGenerator.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <map>
#include <print>
#include <ranges>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

constexpr size_t kExpectedColumns = 24uz;

std::optional<int> parseInt(std::string_view text) {
    if (text.empty()) {
        return std::nullopt;
    }
    int value = 0;
    const char *const end = text.data() + text.size();
    if (const auto [ptr, ec] =
            std::from_chars(text.data(), end, value); // NOLINT(bugprone-suspicious-stringview-data-usage)
        ec == std::errc{} && ptr == end) {
        return value;
    }
    return std::nullopt;
}

std::optional<double> parseDouble(std::string_view text) {
    if (text.empty()) {
        return std::nullopt;
    }
    std::string buf(text);
    char *endPtr = nullptr;
    const double value = std::strtod(buf.c_str(), &endPtr);
    if (endPtr == nullptr || *endPtr != '\0' || !std::isfinite(value)) {
        return std::nullopt;
    }
    return value;
}

std::string htmlEscape(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        switch (c) {
        case '&':
            out.append("&amp;");
            break;
        case '<':
            out.append("&lt;");
            break;
        case '>':
            out.append("&gt;");
            break;
        case '"':
            out.append("&quot;");
            break;
        case '\'':
            out.append("&#39;");
            break;
        default:
            out.push_back(c);
            break;
        }
    }
    return out;
}

std::string jsonEscape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 2uz);
    for (char c : text) {
        switch (c) {
        case '\\':
            out.append("\\\\");
            break;
        case '"':
            out.append("\\\"");
            break;
        case '\n':
            out.append("\\n");
            break;
        case '\r':
            out.append("\\r");
            break;
        case '\t':
            out.append("\\t");
            break;
        case '<':
            out.append("\\u003c");
            break;
        case '>':
            out.append("\\u003e");
            break;
        case '&':
            out.append("\\u0026");
            break;
        default:
            out.push_back(c);
            break;
        }
    }
    return out;
}

std::string sceneShortLabel(std::string_view sceneConfig) {
    const std::filesystem::path p(sceneConfig);
    const std::string stem = p.stem().string();
    return stem.empty() ? std::string(sceneConfig) : stem;
}

bool isHardCategory(const ReportRow &row) noexcept {
    return row.category == "HardShadow";
}

bool isFilteredHardCategory(const ReportRow &row) noexcept {
    return row.category == "FilteredHardShadow";
}

bool isRayTracingRow(const ReportRow &row) noexcept {
    return row.technique == "RayTracing" || row.testName.contains("RayTracing_");
}

bool isShadowVolumesRow(const ReportRow &row) noexcept {
    return row.technique == "HardShadow" || row.technique == "ShadowVolumes" || row.testName.contains("ShadowVolumes_");
}

std::string_view displayTechniqueName(const ReportRow &row) noexcept {
    if (isShadowVolumesRow(row)) {
        return "Shadow Volumes";
    }
    return row.technique;
}

std::string_view categoryLabel(const ReportRow &row) noexcept {
    if (isRayTracingRow(row)) {
        return "Reference (OptiX RT)";
    }
    if (isShadowVolumesRow(row)) {
        return "Stencil";
    }
    if (isFilteredHardCategory(row)) {
        return "Filtered Hard Shadow";
    }
    if (isHardCategory(row)) {
        return "Binary Hard Shadow";
    }
    return "Soft Shadow";
}

std::string_view categoryBadgeClass(const ReportRow &row) noexcept {
    if (isRayTracingRow(row)) {
        return "badge-rt";
    }
    if (isShadowVolumesRow(row)) {
        return "badge-sv";
    }
    if (isFilteredHardCategory(row)) {
        return "badge-fhs";
    }
    if (isHardCategory(row)) {
        return "badge-sm";
    }
    return "badge-soft";
}

std::string_view pointColor(const ReportRow &row) noexcept {
    if (isRayTracingRow(row)) {
        return "#f59e0b";
    }
    if (isShadowVolumesRow(row)) {
        return "#34d399";
    }
    if (row.technique == "TraditionalSM") {
        return "#60a5fa";
    }
    if (row.technique.contains("PCF")) {
        return "#a78bfa";
    }
    if (row.technique == "VSM" || row.technique == "ESM" || row.technique == "EVSM" || row.technique == "MSM") {
        return "#fbbf24";
    }
    if (row.technique == "EDTSM") {
        return "#f472b6";
    }
    return "#38bdf8";
}

std::vector<std::string_view> splitCsvLine(std::string_view line) {
    std::vector<std::string_view> cols;
    cols.reserve(kExpectedColumns);
    size_t start = 0uz;
    while (true) {
        const size_t comma = line.find(',', start);
        if (comma == std::string_view::npos) {
            cols.push_back(line.substr(start));
            break;
        }
        cols.push_back(line.substr(start, comma - start));
        start = comma + 1uz;
    }
    return cols;
}

std::string formatOptDouble(const std::optional<double> &val, int precision, std::string_view suffix = {}) {
    if (!val) {
        return "—";
    }
    return std::format("{:.{}f}{}", *val, precision, suffix);
}

std::string formatJsonOptDouble(const std::optional<double> &val, int precision) {
    if (!val) {
        return "null";
    }
    return std::format("{:.{}f}", *val, precision);
}

std::string buildParetoSvg(std::span<const ReportRow *const> hardRefRows, double rtMedianMs) {
    if (hardRefRows.empty()) {
        return "<div class=\"empty-chart\">No binary hard shadow reference comparison metrics available.</div>";
    }

    constexpr double kW = 540.0;
    constexpr double kH = 310.0;
    constexpr double kPadL = 56.0;
    constexpr double kPadR = 24.0;
    constexpr double kPadT = 22.0;
    constexpr double kPadB = 46.0;
    const double plotW = kW - kPadL - kPadR;
    const double plotH = kH - kPadT - kPadB;

    double maxMs = rtMedianMs > 0.0 ? rtMedianMs : 1.0;
    double minPsnr = 1e9;
    double maxPsnr = -1e9;
    for (const ReportRow *r : hardRefRows) {
        maxMs = std::max(maxMs, r->medianFrameMs);
        minPsnr = std::min(minPsnr, *r->psnrDb);
        maxPsnr = std::max(maxPsnr, *r->psnrDb);
    }

    const double xMax = std::max(1.0, maxMs * 1.15);
    const double yMin = std::floor(std::max(0.0, minPsnr - 2.0));
    const double yMax = std::ceil(std::max(yMin + 5.0, maxPsnr + 2.5));

    auto mapX = [&](double ms) { return kPadL + (ms / xMax) * plotW; };
    auto mapY = [&](double psnr) { return kPadT + plotH - ((psnr - yMin) / (yMax - yMin)) * plotH; };

    std::string svg;
    svg.reserve(4'096uz);
    svg.append(std::format(
        "<svg viewBox=\"0 0 {:.0f} {:.0f}\" class=\"chart-svg\" role=\"img\" aria-label=\"Frame time vs PSNR Pareto "
        "chart\">\n",
        kW, kH));

    for (int i = 0; i <= 4; ++i) {
        const double frac = static_cast<double>(i) / 4.0;
        const double yVal = yMin + frac * (yMax - yMin);
        const double y = mapY(yVal);
        svg.append(std::format(
            "<line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" stroke=\"#2a3346\" stroke-width=\"1\"/>\n",
            kPadL, y, kW - kPadR, y));
        svg.append(std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" fill=\"#94a3b8\" font-size=\"11\" "
                               "text-anchor=\"end\">{:.0f}</text>\n",
                               kPadL - 8.0, y + 4.0, yVal));

        const double xVal = frac * xMax;
        const double x = mapX(xVal);
        svg.append(std::format(
            "<line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" stroke=\"#2a3346\" stroke-width=\"1\"/>\n",
            x, kPadT, x, kPadT + plotH));
        svg.append(std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" fill=\"#94a3b8\" font-size=\"11\" "
                               "text-anchor=\"middle\">{:.1f}</text>\n",
                               x, kPadT + plotH + 18.0, xVal));
    }

    svg.append(std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" fill=\"#cbd5e1\" font-size=\"11\" "
                           "text-anchor=\"middle\">Median Frame Time (ms) &larr; faster</text>\n",
                           kPadL + plotW * 0.5, kH - 8.0));
    svg.append(std::format("<text x=\"16\" y=\"{:.1f}\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"middle\" "
                           "transform=\"rotate(-90 16 {:.1f})\">PSNR (dB) &uarr; closer to RT</text>\n",
                           kPadT + plotH * 0.5, kPadT + plotH * 0.5));

    if (rtMedianMs > 0.0) {
        const double rtx = mapX(rtMedianMs);
        svg.append(std::format("<line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" stroke=\"#f59e0b\" "
                               "stroke-width=\"1.5\" stroke-dasharray=\"5,4\"/>\n",
                               rtx, kPadT, rtx, kPadT + plotH));
        svg.append(std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" fill=\"#fbbf24\" font-size=\"10\" "
                               "text-anchor=\"{}\">RT {:.3f} ms</text>\n",
                               rtx + (rtx > kW * 0.72 ? -5.0 : 5.0), kPadT + 12.0, rtx > kW * 0.72 ? "end" : "start",
                               rtMedianMs));
    }

    for (size_t idx = 0uz; idx < hardRefRows.size(); ++idx) {
        const ReportRow *r = hardRefRows[idx];
        const double cx = mapX(r->medianFrameMs);
        const double cy = mapY(*r->psnrDb);
        const bool labelLeft = cx > kPadL + plotW * 0.72;
        const double labelX = labelLeft ? cx - 9.0 : cx + 9.0;
        const double labelY = (idx % 2uz == 0uz) ? cy - 5.0 : cy + 12.0;

        svg.append(std::format("<g class=\"chart-pt\" data-test=\"{}\">\n", htmlEscape(r->testName)));
        svg.append(std::format("<title>{}: {:.3f} ms | PSNR {:.2f} dB | SSIM {:.5f} | Err {:.3f}%</title>\n",
                               htmlEscape(displayTechniqueName(*r)), r->medianFrameMs, *r->psnrDb,
                               r->ssim.value_or(0.0), r->diffPixelPct.value_or(0.0)));
        svg.append(std::format("<circle cx=\"{:.1f}\" cy=\"{:.1f}\" r=\"6\" fill=\"{}\" stroke=\"#0f172a\" "
                               "stroke-width=\"1.5\"/>\n",
                               cx, cy, pointColor(*r)));
        svg.append(std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" fill=\"#e2e8f0\" font-size=\"10\" "
                               "text-anchor=\"{}\">{}</text>\n",
                               labelX, std::clamp(labelY, kPadT + 10.0, kPadT + plotH - 4.0),
                               labelLeft ? "end" : "start", htmlEscape(displayTechniqueName(*r))));
        svg.append("</g>\n");
    }

    svg.append("</svg>\n");
    return svg;
}

std::string buildFrameTimeBarSvg(std::span<const ReportRow *const> barRows, double rtMedianMs) {
    if (barRows.empty()) {
        return "<div class=\"empty-chart\">No hard/filtered shadow rows available.</div>";
    }

    std::vector<const ReportRow *> sorted(barRows.begin(), barRows.end());
    std::ranges::sort(sorted,
                      [](const ReportRow *a, const ReportRow *b) { return a->medianFrameMs < b->medianFrameMs; });

    double maxMs = 0.0;
    for (const ReportRow *r : sorted) {
        maxMs = std::max(maxMs, r->medianFrameMs);
    }
    maxMs = std::max(maxMs, 0.5);

    constexpr double kW = 540.0;
    constexpr double kRowH = 22.0;
    constexpr double kPadT = 12.0;
    constexpr double kPadB = 18.0;
    constexpr double kLabelW = 148.0;
    constexpr double kValueW = 112.0;
    const double barMaxW = kW - kLabelW - kValueW - 12.0;
    const double kH = kPadT + kPadB + static_cast<double>(sorted.size()) * kRowH;

    std::string svg;
    svg.reserve(4'096uz);
    svg.append(std::format(
        "<svg viewBox=\"0 0 {:.0f} {:.0f}\" class=\"chart-svg\" role=\"img\" aria-label=\"Frame time bar chart\">\n",
        kW, kH));

    for (size_t i = 0uz; i < sorted.size(); ++i) {
        const ReportRow *r = sorted[i];
        const double y = kPadT + static_cast<double>(i) * kRowH;
        const double bw = std::max(2.0, (r->medianFrameMs / maxMs) * barMaxW);
        std::string label;
        if (rtMedianMs > 0.0 && r->medianFrameMs > 0.0 && !isRayTracingRow(*r)) {
            label = std::format("{:.3f} ms ({:.2f}x)", r->medianFrameMs, rtMedianMs / r->medianFrameMs);
        } else {
            label = std::format("{:.3f} ms", r->medianFrameMs);
        }

        svg.append(std::format("<g><title>{} ({}): {:.3f} ms ({:.1f} FPS)</title>",
                               htmlEscape(displayTechniqueName(*r)), categoryLabel(*r), r->medianFrameMs, r->fps));
        svg.append(std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" fill=\"#cbd5e1\" font-size=\"10.5\" "
                               "text-anchor=\"end\">{}</text>",
                               kLabelW - 8.0, y + 14.0, htmlEscape(displayTechniqueName(*r))));
        svg.append(std::format("<rect x=\"{:.1f}\" y=\"{:.1f}\" width=\"{:.1f}\" height=\"13\" rx=\"3\" "
                               "fill=\"{}\" opacity=\"0.9\"/>",
                               kLabelW, y + 4.0, bw, pointColor(*r)));
        svg.append(std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" fill=\"#e2e8f0\" font-size=\"10\">{}</text></g>\n",
                               kLabelW + bw + 6.0, y + 14.0, label));
    }

    svg.append("</svg>\n");
    return svg;
}

std::string buildQualityErrorSvg(std::span<const ReportRow *const> hardRefRows) {
    if (hardRefRows.empty()) {
        return "<div class=\"empty-chart\">No binary hard shadow reference comparison metrics available.</div>";
    }

    std::vector<const ReportRow *> sorted(hardRefRows.begin(), hardRefRows.end());
    std::ranges::sort(sorted, [](const ReportRow *a, const ReportRow *b) { return *a->psnrDb > *b->psnrDb; });

    double maxPsnr = 1.0;
    double maxErr = 0.5;
    for (const ReportRow *r : sorted) {
        maxPsnr = std::max(maxPsnr, *r->psnrDb);
        maxErr = std::max(maxErr, r->diffPixelPct.value_or(0.0));
    }

    constexpr double kW = 1100.0;
    constexpr double kRowH = 24.0;
    constexpr double kPadT = 26.0;
    constexpr double kPadB = 14.0;
    constexpr double kLabelW = 165.0;
    constexpr double kGap = 40.0;
    const double halfBarArea = (kW - kLabelW - kGap - 180.0) * 0.5;
    const double psnrX = kLabelW;
    const double errX = kLabelW + halfBarArea + 80.0 + kGap;
    const double kH = kPadT + kPadB + static_cast<double>(sorted.size()) * kRowH;

    std::string svg;
    svg.reserve(4'096uz);
    svg.append(std::format("<svg viewBox=\"0 0 {:.0f} {:.0f}\" class=\"chart-svg\" role=\"img\" aria-label=\"PSNR and "
                           "error rate chart\">\n",
                           kW, kH));
    svg.append(std::format("<text x=\"{:.1f}\" y=\"16\" fill=\"#94a3b8\" font-size=\"11\" font-weight=\"600\">PSNR "
                           "(dB) &mdash; higher is better</text>\n",
                           psnrX));
    svg.append(std::format("<text x=\"{:.1f}\" y=\"16\" fill=\"#94a3b8\" font-size=\"11\" font-weight=\"600\">Error "
                           "Rate (pixels with max RGB diff &gt; 5) &mdash; lower is better</text>\n",
                           errX));

    for (size_t i = 0uz; i < sorted.size(); ++i) {
        const ReportRow *r = sorted[i];
        const double y = kPadT + static_cast<double>(i) * kRowH;
        const double psnr = *r->psnrDb;
        const double err = r->diffPixelPct.value_or(0.0);
        const double psnrW = std::max(2.0, (psnr / maxPsnr) * halfBarArea);
        const double errW = std::max(2.0, (err / maxErr) * halfBarArea);

        svg.append(std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" fill=\"#cbd5e1\" font-size=\"10.5\" "
                               "text-anchor=\"end\">{}</text>",
                               kLabelW - 10.0, y + 14.0, htmlEscape(displayTechniqueName(*r))));
        svg.append(std::format("<rect x=\"{:.1f}\" y=\"{:.1f}\" width=\"{:.1f}\" height=\"13\" rx=\"3\" "
                               "fill=\"{}\" opacity=\"0.9\"/>",
                               psnrX, y + 4.0, psnrW, pointColor(*r)));
        svg.append(std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" fill=\"#e2e8f0\" font-size=\"10\">{:.2f} dB</text>",
                               psnrX + psnrW + 6.0, y + 14.0, psnr));
        svg.append(std::format("<rect x=\"{:.1f}\" y=\"{:.1f}\" width=\"{:.1f}\" height=\"13\" rx=\"3\" "
                               "fill=\"#fb7185\" opacity=\"0.85\"/>",
                               errX, y + 4.0, errW));
        svg.append(std::format("<text x=\"{:.1f}\" y=\"{:.1f}\" fill=\"#fecdd3\" font-size=\"10\">{:.3f}%</text>\n",
                               errX + errW + 6.0, y + 14.0, err));
    }

    svg.append("</svg>\n");
    return svg;
}

void appendScenePanel(std::string &html, const std::string &sceneConfig, std::span<const ReportRow *const> sceneRows,
                      bool isActive) {
    const std::string shortName = sceneShortLabel(sceneConfig);
    std::vector<const ReportRow *> hardRows;
    std::vector<const ReportRow *> hardRefRows;
    std::vector<const ReportRow *> filteredRows;
    std::vector<const ReportRow *> nonSoftRows;
    std::vector<const ReportRow *> softRows;

    int passCount = 0;
    int failCount = 0;
    const ReportRow *rtRow = nullptr;
    const ReportRow *fastestBinary = nullptr;
    const ReportRow *bestBinary = nullptr;

    for (const ReportRow *row : sceneRows) {
        if (row->status == "PASS") {
            passCount++;
        } else {
            failCount++;
        }
        if (isHardCategory(*row)) {
            hardRows.push_back(row);
            nonSoftRows.push_back(row);
            if (isRayTracingRow(*row)) {
                rtRow = row;
            } else if (fastestBinary == nullptr || row->medianFrameMs < fastestBinary->medianFrameMs) {
                fastestBinary = row;
            }
            if (row->psnrDb.has_value()) {
                hardRefRows.push_back(row);
                if (bestBinary == nullptr || *row->psnrDb > *bestBinary->psnrDb) {
                    bestBinary = row;
                }
            }
        } else if (isFilteredHardCategory(*row)) {
            filteredRows.push_back(row);
            nonSoftRows.push_back(row);
        } else {
            softRows.push_back(row);
        }
    }

    const double rtMedianMs = (rtRow != nullptr) ? rtRow->medianFrameMs : 0.0;

    std::ranges::sort(hardRows, [](const ReportRow *a, const ReportRow *b) {
        if (isRayTracingRow(*a) != isRayTracingRow(*b)) {
            return isRayTracingRow(*a);
        }
        if (a->psnrDb.has_value() != b->psnrDb.has_value()) {
            return a->psnrDb.has_value();
        }
        if (a->psnrDb && b->psnrDb && *a->psnrDb != *b->psnrDb) {
            return *a->psnrDb > *b->psnrDb;
        }
        return a->medianFrameMs < b->medianFrameMs;
    });

    std::ranges::sort(filteredRows,
                      [](const ReportRow *a, const ReportRow *b) { return a->medianFrameMs < b->medianFrameMs; });
    std::ranges::sort(softRows,
                      [](const ReportRow *a, const ReportRow *b) { return a->medianFrameMs < b->medianFrameMs; });

    html.append(std::format("<div class=\"scene-panel{}\" data-scene=\"{}\">\n", isActive ? "" : " hidden",
                            htmlEscape(shortName)));

    // KPI Cards
    html.append("<section class=\"kpi-grid\">\n");
    html.append(std::format("<div class=\"kpi\"><div class=\"kpi-label\">Pass Rate ({})</div>"
                            "<div class=\"kpi-value\" style=\"color:{}\">{} / {}</div>"
                            "<div class=\"kpi-sub\">{} binary &middot; {} filtered hard &middot; {} soft</div></div>\n",
                            htmlEscape(shortName), failCount == 0 ? "#4ade80" : "#f87171", passCount, sceneRows.size(),
                            hardRows.size(), filteredRows.size(), softRows.size()));

    if (rtRow != nullptr) {
        html.append(std::format("<div class=\"kpi\"><div class=\"kpi-label\">Inline OptiX RT Reference</div>"
                                "<div class=\"kpi-value\" style=\"color:#fcd34d\">{:.3f} ms</div>"
                                "<div class=\"kpi-sub\">{:.1f} FPS &middot; {}</div></div>\n",
                                rtRow->medianFrameMs, rtRow->fps, htmlEscape(rtRow->outputImage)));
    } else {
        html.append(
            "<div class=\"kpi\"><div class=\"kpi-label\">Inline OptiX RT Reference</div>"
            "<div class=\"kpi-value\">N/A</div><div class=\"kpi-sub\">No RayTracing run recorded</div></div>\n");
    }

    if (fastestBinary != nullptr) {
        const std::string speedupStr = (rtMedianMs > 0.0 && fastestBinary->medianFrameMs > 0.0)
                                           ? std::format("{:.2f}x vs RT", rtMedianMs / fastestBinary->medianFrameMs)
                                           : "—";
        html.append(std::format("<div class=\"kpi\"><div class=\"kpi-label\">Fastest Binary Hard Shadow</div>"
                                "<div class=\"kpi-value\" style=\"color:#34d399\">{}</div>"
                                "<div class=\"kpi-sub\">{:.3f} ms &middot; {:.1f} FPS &middot; {}</div></div>\n",
                                htmlEscape(displayTechniqueName(*fastestBinary)), fastestBinary->medianFrameMs,
                                fastestBinary->fps, speedupStr));
    }

    if (bestBinary != nullptr) {
        html.append(
            std::format("<div class=\"kpi\"><div class=\"kpi-label\">Closest Binary to OptiX RT</div>"
                        "<div class=\"kpi-value\" style=\"color:#38bdf8\">{}</div>"
                        "<div class=\"kpi-sub\">PSNR {:.2f} dB &middot; SSIM {:.5f} &middot; Err {:.3f}%</div></div>\n",
                        htmlEscape(displayTechniqueName(*bestBinary)), *bestBinary->psnrDb,
                        bestBinary->ssim.value_or(0.0), bestBinary->diffPixelPct.value_or(0.0)));
    }
    html.append("</section>\n");

    // Charts
    html.append("<section class=\"charts-grid\">\n");
    html.append("<div class=\"card\"><h2>Quality vs Performance Pareto (Binary Hard Shadows)</h2>\n");
    html.append(buildParetoSvg(hardRefRows, rtMedianMs));
    html.append("</div>\n");
    html.append("<div class=\"card\"><h2>Hard &amp; Filtered Hard Shadow Frame Time (ms)</h2>\n");
    html.append(buildFrameTimeBarSvg(nonSoftRows, rtMedianMs));
    html.append("</div>\n</section>\n");

    html.append("<section class=\"card\"><h2>Visual Quality (PSNR) &amp; Error Rate &mdash; Binary Hard Shadows vs "
                "OptiX RT</h2>\n");
    html.append(buildQualityErrorSvg(hardRefRows));
    html.append("</section>\n");

    // Table 1: Binary Hard Shadows
    html.append("<section class=\"card\" data-section=\"hard\"><h2>Hard Shadows (Binary &mdash; Compared to OptiX RT "
                "Reference)</h2>\n");
    html.append("<div class=\"table-wrap\"><table><thead><tr>"
                "<th data-type=\"str\">Technique</th>"
                "<th data-type=\"str\">Status</th>"
                "<th data-type=\"num\" class=\"num\">Median (ms)</th>"
                "<th data-type=\"num\" class=\"num\">Speedup vs RT</th>"
                "<th data-type=\"num\" class=\"num\">Avg (Min&ndash;Max) ms</th>"
                "<th data-type=\"num\" class=\"num\">FPS</th>"
                "<th data-type=\"num\" class=\"num\">PSNR (dB)</th>"
                "<th data-type=\"num\" class=\"num\">SSIM</th>"
                "<th data-type=\"num\" class=\"num\">RMSE</th>"
                "<th data-type=\"num\" class=\"num\">Error &gt;5 (%)</th>"
                "<th>Render</th>"
                "<th>4&times; Error Map</th>"
                "</tr></thead><tbody>\n");

    for (const ReportRow *r : hardRows) {
        const double speedup = (rtMedianMs > 0.0 && r->medianFrameMs > 0.0) ? (rtMedianMs / r->medianFrameMs) : 0.0;
        const std::string speedupText = (rtMedianMs > 0.0 && !isRayTracingRow(*r) && speedup > 0.0)
                                            ? std::format("{:.2f}x", speedup)
                                            : (isRayTracingRow(*r) ? "ref" : "—");
        const std::string diffCell =
            r->diffImage.empty()
                ? "<span style=\"color:#64748b\">&mdash;</span>"
                : std::format("<img class=\"thumb\" loading=\"lazy\" src=\"{}\" alt=\"{} error heatmap\">",
                              htmlEscape(r->diffImage), htmlEscape(displayTechniqueName(*r)));

        html.append(std::format(
            "<tr data-test=\"{}\" data-cat=\"hard\" data-status=\"{}\" data-search=\"{} {}\">"
            "<td><strong>{}</strong><span class=\"badge {}\">{}</span></td>"
            "<td class=\"{}\">{}</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{:.3f}</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{}</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{:.3f} ({:.3f}&ndash;{:.3f})</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{:.1f}</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{}</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{}</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{}</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{}</td>"
            "<td><img class=\"thumb\" loading=\"lazy\" src=\"{}\" alt=\"{}\"></td>"
            "<td>{}</td></tr>\n",
            htmlEscape(r->testName), htmlEscape(r->status), htmlEscape(displayTechniqueName(*r)), htmlEscape(shortName),
            htmlEscape(displayTechniqueName(*r)), categoryBadgeClass(*r), categoryLabel(*r),
            r->status == "PASS" ? "status-pass" : "status-fail", htmlEscape(r->status), r->medianFrameMs,
            r->medianFrameMs, isRayTracingRow(*r) ? 1.0 : speedup, speedupText, r->avgFrameMs, r->avgFrameMs,
            r->minFrameMs, r->maxFrameMs, r->fps, r->fps, r->psnrDb.value_or(-1.0), formatOptDouble(r->psnrDb, 2),
            r->ssim.value_or(-1.0), formatOptDouble(r->ssim, 5), r->rmse.value_or(999.0), formatOptDouble(r->rmse, 3),
            r->diffPixelPct.value_or(999.0), formatOptDouble(r->diffPixelPct, 3, "%"), htmlEscape(r->outputImage),
            htmlEscape(displayTechniqueName(*r)), diffCell));
    }
    html.append("</tbody></table></div></section>\n");

    // Table 2: Filtered Hard Shadows
    html.append("<section class=\"card\" data-section=\"filtered\"><h2>Filtered Hard Shadows (Non-Binary &mdash; Not "
                "Compared to Ray Tracing)</h2>\n");
    html.append("<div class=\"table-wrap\"><table><thead><tr>"
                "<th data-type=\"str\">Technique</th>"
                "<th data-type=\"str\">Status</th>"
                "<th data-type=\"num\" class=\"num\">Median (ms)</th>"
                "<th data-type=\"num\" class=\"num\">Speedup vs RT</th>"
                "<th data-type=\"num\" class=\"num\">Avg (Min&ndash;Max) ms</th>"
                "<th data-type=\"num\" class=\"num\">FPS</th>"
                "<th data-type=\"num\" class=\"num\">Budget (ms)</th>"
                "<th data-type=\"num\" class=\"num\">Mean Luma</th>"
                "<th data-type=\"num\" class=\"num\">Stddev Luma</th>"
                "<th>Render</th>"
                "</tr></thead><tbody>\n");

    for (const ReportRow *r : filteredRows) {
        const double speedup = (rtMedianMs > 0.0 && r->medianFrameMs > 0.0) ? (rtMedianMs / r->medianFrameMs) : 0.0;
        const std::string speedupText = speedup > 0.0 ? std::format("{:.2f}x", speedup) : "—";
        html.append(std::format("<tr data-test=\"{}\" data-cat=\"filtered\" data-status=\"{}\" data-search=\"{} {}\">"
                                "<td><strong>{}</strong><span class=\"badge {}\">{}</span></td>"
                                "<td class=\"{}\">{}</td>"
                                "<td class=\"num\" data-sort=\"{:.6f}\">{:.3f}</td>"
                                "<td class=\"num\" data-sort=\"{:.6f}\">{}</td>"
                                "<td class=\"num\" data-sort=\"{:.6f}\">{:.3f} ({:.3f}&ndash;{:.3f})</td>"
                                "<td class=\"num\" data-sort=\"{:.6f}\">{:.1f}</td>"
                                "<td class=\"num\" data-sort=\"{}\">{}</td>"
                                "<td class=\"num\" data-sort=\"{:.6f}\">{:.2f}</td>"
                                "<td class=\"num\" data-sort=\"{:.6f}\">{:.2f}</td>"
                                "<td><img class=\"thumb\" loading=\"lazy\" src=\"{}\" alt=\"{}\"></td></tr>\n",
                                htmlEscape(r->testName), htmlEscape(r->status), htmlEscape(r->technique),
                                htmlEscape(shortName), htmlEscape(r->technique), categoryBadgeClass(*r),
                                categoryLabel(*r), r->status == "PASS" ? "status-pass" : "status-fail",
                                htmlEscape(r->status), r->medianFrameMs, r->medianFrameMs, speedup, speedupText,
                                r->avgFrameMs, r->avgFrameMs, r->minFrameMs, r->maxFrameMs, r->fps, r->fps,
                                htmlEscape(r->budgetMs), htmlEscape(r->budgetMs), r->meanLuma, r->meanLuma,
                                r->stddevLuma, r->stddevLuma, htmlEscape(r->outputImage), htmlEscape(r->technique)));
    }
    html.append("</tbody></table></div></section>\n");

    // Table 3: Soft Shadows
    html.append("<section class=\"card\" data-section=\"soft\"><h2>Soft Shadows (Unchanged Baseline)</h2>\n");
    html.append("<div class=\"table-wrap\"><table><thead><tr>"
                "<th data-type=\"str\">Technique</th>"
                "<th data-type=\"str\">Status</th>"
                "<th data-type=\"num\" class=\"num\">Median (ms)</th>"
                "<th data-type=\"num\" class=\"num\">Avg (Min&ndash;Max) ms</th>"
                "<th data-type=\"num\" class=\"num\">FPS</th>"
                "<th data-type=\"num\" class=\"num\">Budget (ms)</th>"
                "<th data-type=\"num\" class=\"num\">Mean Luma</th>"
                "<th data-type=\"num\" class=\"num\">Stddev Luma</th>"
                "<th>Render</th>"
                "</tr></thead><tbody>\n");

    for (const ReportRow *r : softRows) {
        html.append(std::format(
            "<tr data-test=\"{}\" data-cat=\"soft\" data-status=\"{}\" data-search=\"{} {}\">"
            "<td><strong>{}</strong><span class=\"badge badge-soft\">Soft Shadow</span></td>"
            "<td class=\"{}\">{}</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{:.3f}</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{:.3f} ({:.3f}&ndash;{:.3f})</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{:.1f}</td>"
            "<td class=\"num\" data-sort=\"{}\">{}</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{:.2f}</td>"
            "<td class=\"num\" data-sort=\"{:.6f}\">{:.2f}</td>"
            "<td><img class=\"thumb\" loading=\"lazy\" src=\"{}\" alt=\"{}\"></td></tr>\n",
            htmlEscape(r->testName), htmlEscape(r->status), htmlEscape(r->technique), htmlEscape(shortName),
            htmlEscape(r->technique), r->status == "PASS" ? "status-pass" : "status-fail", htmlEscape(r->status),
            r->medianFrameMs, r->medianFrameMs, r->avgFrameMs, r->avgFrameMs, r->minFrameMs, r->maxFrameMs, r->fps,
            r->fps, htmlEscape(r->budgetMs), htmlEscape(r->budgetMs), r->meanLuma, r->meanLuma, r->stddevLuma,
            r->stddevLuma, htmlEscape(r->outputImage), htmlEscape(r->technique)));
    }
    html.append("</tbody></table></div></section>\n");
    html.append("</div>\n");
}

} // namespace

std::vector<ReportRow> parseMetricsCsv(std::string_view csvContent) {
    std::vector<ReportRow> rows;
    for (const auto lineRange : csvContent | std::views::split('\n')) {
        std::string_view line(lineRange);
        if (line.ends_with('\r')) {
            line.remove_suffix(1uz);
        }
        if (line.empty() || line == kMetricsCsvHeader || line.starts_with("test_name,")) {
            continue;
        }
        const auto cols = splitCsvLine(line);
        if (cols.size() != kExpectedColumns) {
            continue;
        }

        ReportRow row;
        row.testName = std::string(cols[0]);
        row.technique = std::string(cols[1]);
        row.category = std::string(cols[2]);
        row.scene = std::string(cols[3]);
        row.width = parseInt(cols[4]).value_or(0);
        row.height = parseInt(cols[5]).value_or(0);
        row.frames = parseInt(cols[6]).value_or(0);
        row.medianFrameMs = parseDouble(cols[7]).value_or(0.0);
        row.avgFrameMs = parseDouble(cols[8]).value_or(0.0);
        row.minFrameMs = parseDouble(cols[9]).value_or(0.0);
        row.maxFrameMs = parseDouble(cols[10]).value_or(0.0);
        row.fps = parseDouble(cols[11]).value_or(0.0);
        row.budgetMs = std::string(cols[12]);
        row.meanLuma = parseDouble(cols[13]).value_or(0.0);
        row.stddevLuma = parseDouble(cols[14]).value_or(0.0);
        row.referenceImage = std::string(cols[15]);
        row.psnrDb = parseDouble(cols[16]);
        row.ssim = parseDouble(cols[17]);
        row.rmse = parseDouble(cols[18]);
        row.diffPixelPct = parseDouble(cols[19]);
        row.diffImage = std::string(cols[20]);
        row.status = std::string(cols[21]);
        row.updatedAt = std::string(cols[22]);
        row.outputImage = std::string(cols[23]);
        rows.push_back(std::move(row));
    }
    return rows;
}

std::string generateHtmlReport(std::span<const ReportRow> rows) {
    std::map<std::string, std::vector<const ReportRow *>> byScene;
    std::set<std::string> resolutions;
    std::string latestTimestamp;
    int totalPass = 0;
    int totalFail = 0;

    for (const ReportRow &row : rows) {
        if (row.status == "PASS") {
            totalPass++;
        } else {
            totalFail++;
        }
        if (row.width > 0 && row.height > 0) {
            resolutions.insert(std::format("{}x{}", row.width, row.height));
        }
        if (row.updatedAt > latestTimestamp) {
            latestTimestamp = row.updatedAt;
        }
        byScene[row.scene].push_back(&row);
    }

    std::string resSummary;
    for (const auto &res : resolutions) {
        if (!resSummary.empty()) {
            resSummary.append(", ");
        }
        resSummary.append(res);
    }
    if (resSummary.empty()) {
        resSummary = "N/A";
    }

    std::string html;
    html.reserve(131'072uz);

    html.append(R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Real-Time Shadows &mdash; Evaluation Report</title>
<style>
:root {
  --bg: #0b1120;
  --surface: #111827;
  --surface-2: #172033;
  --border: #263248;
  --text: #e2e8f0;
  --muted: #94a3b8;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.45;
}
.container { max-width: 1480px; margin: 0 auto; padding: 24px 24px 56px; }
header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 18px;
  margin-bottom: 18px;
}
h1 { margin: 0; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em; }
.meta { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px; font-size: 0.85rem; color: var(--muted); }
.chip {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 3px 10px;
  font-size: 0.8rem;
  color: var(--text);
}
.chip-rt { border-color: rgba(245, 158, 11, 0.5); color: #fcd34d; }
.scene-tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
.scene-tab {
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--muted);
  border-radius: 10px;
  padding: 9px 18px;
  font-size: 0.92rem;
  font-weight: 600;
  cursor: pointer;
}
.scene-tab.active { background: #1e293b; color: #fff; border-color: #f59e0b; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 14px;
  margin-bottom: 22px;
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
}
.kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.kpi-value { font-size: 1.5rem; font-weight: 700; margin: 6px 0 4px; }
.kpi-sub { font-size: 0.82rem; color: var(--muted); }
.charts-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
  gap: 16px;
  margin-bottom: 20px;
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
  margin-bottom: 20px;
}
.card h2 { margin: 0 0 12px; font-size: 1.02rem; font-weight: 600; color: #f1f5f9; }
.chart-svg { width: 100%; height: auto; display: block; }
.empty-chart { color: var(--muted); font-size: 0.9rem; padding: 24px 0; text-align: center; }
.controls {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-bottom: 18px;
}
.pill-group { display: flex; flex-wrap: wrap; gap: 6px; }
.pill {
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--muted);
  border-radius: 8px;
  padding: 6px 12px;
  font-size: 0.84rem;
  cursor: pointer;
}
.pill.active { background: #1e293b; color: #fff; border-color: #38bdf8; }
.search {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  color: var(--text);
  padding: 7px 12px;
  min-width: 240px;
  font-size: 0.86rem;
}
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
th, td {
  padding: 9px 10px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  white-space: nowrap;
}
th {
  background: var(--surface-2);
  color: #cbd5e1;
  font-weight: 600;
  cursor: pointer;
  user-select: none;
  position: sticky;
  top: 0;
}
th:hover { color: #fff; }
tbody tr { cursor: pointer; transition: background 0.12s ease; }
tbody tr:hover { background: rgba(56, 189, 248, 0.08); }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.badge {
  display: inline-block;
  font-size: 0.72rem;
  padding: 2px 7px;
  border-radius: 6px;
  font-weight: 600;
  margin-left: 6px;
}
.badge-rt { background: rgba(245, 158, 11, 0.18); color: #fcd34d; }
.badge-sv { background: rgba(52, 211, 153, 0.18); color: #6ee7b7; }
.badge-sm { background: rgba(56, 189, 248, 0.18); color: #7dd3fc; }
.badge-fhs { background: rgba(244, 114, 182, 0.18); color: #f9a8d4; }
.badge-soft { background: rgba(167, 139, 250, 0.18); color: #c4b5fd; }
.status-pass { color: #4ade80; font-weight: 700; }
.status-fail { color: #f87171; font-weight: 700; }
.thumb {
  width: 96px;
  height: 54px;
  object-fit: cover;
  border-radius: 5px;
  border: 1px solid var(--border);
  display: block;
  background: #000;
}
.hidden { display: none !important; }
.modal {
  position: fixed;
  inset: 0;
  background: rgba(2, 6, 23, 0.88);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
  padding: 20px;
}
.modal-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  max-width: 1320px;
  width: 100%;
  max-height: 94vh;
  overflow: auto;
  padding: 18px;
}
.modal-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
}
.modal-title { font-size: 1.12rem; font-weight: 700; }
.modal-metrics { font-size: 0.82rem; color: var(--muted); margin-bottom: 12px; }
.split-stage {
  position: relative;
  width: 100%;
  max-height: 70vh;
  aspect-ratio: 16 / 9;
  overflow: hidden;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: #000;
}
.split-stage img {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
}
.split-divider {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 2px;
  background: #fbbf24;
  pointer-events: none;
}
.split-label {
  position: absolute;
  top: 10px;
  background: rgba(15, 23, 42, 0.8);
  color: #fff;
  font-size: 0.78rem;
  padding: 3px 8px;
  border-radius: 6px;
}
.side-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 10px; }
.side-grid figure { margin: 0; }
.side-grid img { width: 100%; border-radius: 8px; border: 1px solid var(--border); display: block; background: #000; }
.side-grid figcaption { font-size: 0.8rem; color: var(--muted); margin-top: 4px; text-align: center; }
.slider-row { display: flex; align-items: center; gap: 10px; margin-top: 10px; font-size: 0.82rem; color: var(--muted); }
.slider-row input { flex: 1; }
</style>
</head>
<body>
<div class="container">
)HTML");

    html.append("<header><div><h1>Real-Time Shadows &mdash; Evaluation Report</h1>\n");
    html.append(std::format("<div class=\"meta\">"
                            "<span class=\"chip\">Scenes: {}</span>"
                            "<span class=\"chip\">Resolution: {}</span>"
                            "<span class=\"chip chip-rt\">Reference: Inline OptiX RT Cores (Binary Only)</span>"
                            "<span class=\"chip\">Updated: {}</span>"
                            "</div></div>\n",
                            byScene.size(), htmlEscape(resSummary),
                            latestTimestamp.empty() ? "N/A" : htmlEscape(latestTimestamp)));
    html.append(
        std::format("<div><span class=\"chip\">{} total tests &middot; <strong style=\"color:#4ade80\">{} PASS</strong>"
                    " &middot; <strong style=\"color:{}\">{} FAIL</strong></span></div></header>\n",
                    rows.size(), totalPass, totalFail > 0 ? "#f87171" : "#94a3b8", totalFail));

    // Scene tabs
    html.append("<nav class=\"scene-tabs\" id=\"sceneTabs\">\n");
    bool firstTab = true;
    for (const auto &[sceneConfig, sceneRows] : byScene) {
        const std::string shortName = sceneShortLabel(sceneConfig);
        html.append(std::format("<button class=\"scene-tab{}\" data-scene=\"{}\">{} ({} tests)</button>\n",
                                firstTab ? " active" : "", htmlEscape(shortName), htmlEscape(shortName),
                                sceneRows.size()));
        firstTab = false;
    }
    html.append("</nav>\n");

    // Global category/status/search controls
    html.append(R"HTML(<section class="controls">
  <div class="pill-group" id="catFilters">
    <button class="pill active" data-cat="all">All Categories</button>
    <button class="pill" data-cat="hard">Hard Shadows (Binary)</button>
    <button class="pill" data-cat="filtered">Filtered Hard Shadows</button>
    <button class="pill" data-cat="soft">Soft Shadows</button>
  </div>
  <div class="pill-group" id="statusFilters">
    <button class="pill active" data-status="all">All Status</button>
    <button class="pill" data-status="PASS">PASS</button>
    <button class="pill" data-status="FAIL">FAIL</button>
  </div>
  <input type="search" id="searchInput" class="search" placeholder="Filter by technique...">
</section>
)HTML");

    bool firstPanel = true;
    for (const auto &[sceneConfig, sceneRows] : byScene) {
        appendScenePanel(html, sceneConfig, sceneRows, firstPanel);
        firstPanel = false;
    }

    html.append(R"HTML(</div>
<div class="modal hidden" id="modal" role="dialog" aria-modal="true">
  <div class="modal-box">
    <div class="modal-head">
      <div class="modal-title" id="modalTitle"></div>
      <div class="pill-group" id="modalModes">
        <button class="pill active" data-mode="split">Split Slider</button>
        <button class="pill" data-mode="side">Side-by-Side</button>
        <button class="pill" data-mode="diff">Error Heatmap</button>
      </div>
      <div class="pill-group">
        <button class="pill" id="modalPrev">&larr; Prev</button>
        <button class="pill" id="modalNext">Next &rarr;</button>
        <button class="pill" id="modalClose">&times; Close</button>
      </div>
    </div>
    <div class="modal-metrics" id="modalMetrics"></div>
    <div id="modalBody"></div>
  </div>
</div>
<script>
const ROWS = [
)HTML");

    for (size_t i = 0uz; i < rows.size(); ++i) {
        const ReportRow &r = rows[i];
        html.append(std::format(
            "{{\"testName\":\"{}\",\"technique\":\"{}\",\"category\":\"{}\",\"scene\":\"{}\",\"status\":\"{}\","
            "\"medianMs\":{:.3f},\"avgMs\":{:.3f},\"minMs\":{:.3f},\"maxMs\":{:.3f},\"fps\":{:.2f},"
            "\"psnr\":{},\"ssim\":{},\"rmse\":{},\"diffPct\":{},\"refImg\":\"{}\",\"diffImg\":\"{}\","
            "\"outImg\":\"{}\",\"meanLuma\":{:.2f},\"stddevLuma\":{:.2f}}}{}\n",
            jsonEscape(r.testName), jsonEscape(displayTechniqueName(r)), jsonEscape(r.category),
            jsonEscape(sceneShortLabel(r.scene)), jsonEscape(r.status), r.medianFrameMs, r.avgFrameMs, r.minFrameMs,
            r.maxFrameMs, r.fps, formatJsonOptDouble(r.psnrDb, 2), formatJsonOptDouble(r.ssim, 5),
            formatJsonOptDouble(r.rmse, 3), formatJsonOptDouble(r.diffPixelPct, 3), jsonEscape(r.referenceImage),
            jsonEscape(r.diffImage), jsonEscape(r.outputImage), r.meanLuma, r.stddevLuma,
            (i + 1uz < rows.size()) ? "," : ""));
    }

    html.append(R"HTML(];
const byTest = Object.fromEntries(ROWS.map((r, i) => [r.testName, i]));
let activeCat = 'all', activeStatus = 'all', modalIdx = -1, modalMode = 'split';

function applyFilters() {
  const q = document.getElementById('searchInput').value.trim().toLowerCase();
  document.querySelectorAll('[data-section]').forEach(sec => {
    sec.classList.toggle('hidden', activeCat !== 'all' && sec.dataset.section !== activeCat);
  });
  document.querySelectorAll('tbody tr').forEach(tr => {
    const okCat = activeCat === 'all' || tr.dataset.cat === activeCat;
    const okStatus = activeStatus === 'all' || tr.dataset.status === activeStatus;
    const okSearch = !q || tr.dataset.search.toLowerCase().includes(q);
    tr.classList.toggle('hidden', !(okCat && okStatus && okSearch));
  });
}

document.querySelectorAll('.scene-tab').forEach(tab => tab.addEventListener('click', () => {
  document.querySelectorAll('.scene-tab').forEach(t => t.classList.remove('active'));
  tab.classList.add('active');
  const scene = tab.dataset.scene;
  document.querySelectorAll('.scene-panel').forEach(p => p.classList.toggle('hidden', p.dataset.scene !== scene));
}));
document.querySelectorAll('#catFilters .pill').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('#catFilters .pill').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  activeCat = btn.dataset.cat;
  applyFilters();
}));
document.querySelectorAll('#statusFilters .pill').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('#statusFilters .pill').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  activeStatus = btn.dataset.status;
  applyFilters();
}));
document.getElementById('searchInput').addEventListener('input', applyFilters);

document.querySelectorAll('table th').forEach(th => {
  let asc = th.dataset.type === 'str';
  th.addEventListener('click', () => {
    const table = th.closest('table');
    const tbody = table.querySelector('tbody');
    const idx = Array.from(th.parentNode.children).indexOf(th);
    const isNum = th.dataset.type === 'num';
    const trs = Array.from(tbody.querySelectorAll('tr'));
    trs.sort((a, b) => {
      const ca = a.children[idx], cb = b.children[idx];
      if (isNum) {
        const va = parseFloat(ca.dataset.sort ?? ca.textContent) || 0;
        const vb = parseFloat(cb.dataset.sort ?? cb.textContent) || 0;
        return asc ? va - vb : vb - va;
      }
      return asc ? ca.textContent.localeCompare(cb.textContent) : cb.textContent.localeCompare(ca.textContent);
    });
    asc = !asc;
    trs.forEach(tr => tbody.appendChild(tr));
  });
});

function renderModal() {
  if (modalIdx < 0 || modalIdx >= ROWS.length) return;
  const r = ROWS[modalIdx];
  const hasRef = Boolean(r.refImg && r.diffImg);
  document.getElementById('modalTitle').textContent = r.technique + ' (' + r.scene + ')';
  document.getElementById('modalModes').classList.toggle('hidden', !hasRef);
  let metrics = r.status + ' | ' + r.category + ' | Median ' + r.medianMs.toFixed(3) + ' ms (' + r.fps.toFixed(1) + ' FPS)';
  if (r.psnr !== null) {
    metrics += ' | PSNR ' + r.psnr.toFixed(2) + ' dB | SSIM ' + r.ssim.toFixed(5) + ' | RMSE ' + r.rmse.toFixed(3) + ' | Err(>5) ' + r.diffPct.toFixed(3) + '%';
  } else {
    metrics += ' | Mean luma ' + r.meanLuma.toFixed(2) + ' | Stddev ' + r.stddevLuma.toFixed(2);
  }
  document.getElementById('modalMetrics').textContent = metrics;
  const body = document.getElementById('modalBody');
  if (!hasRef) {
    body.innerHTML = '<div class="side-grid"><figure><img src="' + r.outImg + '" alt="' + r.technique + '"><figcaption>' + r.technique + ' (' + r.scene + ')</figcaption></figure></div>';
    return;
  }
  if (modalMode === 'diff') {
    body.innerHTML = '<div class="side-grid"><figure><img src="' + r.diffImg + '" alt="Error heatmap"><figcaption>4&times; Amplified Error Heatmap vs ' + r.refImg + '</figcaption></figure></div>';
  } else if (modalMode === 'side') {
    body.innerHTML = '<div class="side-grid">'
      + '<figure><img src="' + r.outImg + '" alt="' + r.technique + '"><figcaption>' + r.technique + '</figcaption></figure>'
      + '<figure><img src="' + r.refImg + '" alt="Reference"><figcaption>OptiX Reference (' + r.refImg + ')</figcaption></figure>'
      + '<figure><img src="' + r.diffImg + '" alt="Error heatmap"><figcaption>4&times; Error Heatmap</figcaption></figure></div>';
  } else {
    body.innerHTML = '<div class="split-stage">'
      + '<img src="' + r.refImg + '" alt="Reference">'
      + '<img id="splitTop" src="' + r.outImg + '" style="clip-path:inset(0 50% 0 0)" alt="' + r.technique + '">'
      + '<div class="split-divider" id="splitLine" style="left:50%"></div>'
      + '<div class="split-label" style="left:10px">' + r.technique + '</div>'
      + '<div class="split-label" style="right:10px">OptiX Reference</div>'
      + '</div>'
      + '<div class="slider-row"><span>0%</span><input type="range" id="splitSlider" min="0" max="100" value="50"><span>100%</span></div>';
    const slider = document.getElementById('splitSlider');
    slider.addEventListener('input', () => {
      const pct = slider.value;
      document.getElementById('splitTop').style.clipPath = 'inset(0 ' + (100 - pct) + '% 0 0)';
      document.getElementById('splitLine').style.left = pct + '%';
    });
  }
}

function openModal(testName) {
  if (!(testName in byTest)) return;
  modalIdx = byTest[testName];
  document.getElementById('modal').classList.remove('hidden');
  renderModal();
}

document.querySelectorAll('tbody tr').forEach(tr => tr.addEventListener('click', () => openModal(tr.dataset.test)));
document.querySelectorAll('.chart-pt').forEach(pt => pt.addEventListener('click', () => openModal(pt.dataset.test)));
document.querySelectorAll('#modalModes .pill').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('#modalModes .pill').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  modalMode = btn.dataset.mode;
  renderModal();
}));
document.getElementById('modalClose').addEventListener('click', () => document.getElementById('modal').classList.add('hidden'));
document.getElementById('modal').addEventListener('click', e => { if (e.target.id === 'modal') e.target.classList.add('hidden'); });
document.getElementById('modalPrev').addEventListener('click', () => { modalIdx = (modalIdx - 1 + ROWS.length) % ROWS.length; renderModal(); });
document.getElementById('modalNext').addEventListener('click', () => { modalIdx = (modalIdx + 1) % ROWS.length; renderModal(); });
window.addEventListener('keydown', e => {
  if (document.getElementById('modal').classList.contains('hidden')) return;
  if (e.key === 'Escape') document.getElementById('modal').classList.add('hidden');
  if (e.key === 'ArrowLeft') { modalIdx = (modalIdx - 1 + ROWS.length) % ROWS.length; renderModal(); }
  if (e.key === 'ArrowRight') { modalIdx = (modalIdx + 1) % ROWS.length; renderModal(); }
});
</script>
</body>
</html>
)HTML");

    return html;
}

bool writeHtmlReportFile(const std::filesystem::path &reportPath, std::string_view csvContent) {
    std::error_code ec;
    if (reportPath.has_parent_path()) {
        std::filesystem::create_directories(reportPath.parent_path(), ec);
        if (ec) {
            std::println(stderr, "FAIL: Could not create report directory \"{}\": {}",
                         reportPath.parent_path().string(), ec.message());
            return false;
        }
    }

    const auto rows = parseMetricsCsv(csvContent);
    const std::string html = generateHtmlReport(rows);

    std::filesystem::path tmpPath = reportPath;
    tmpPath += ".tmp";

    {
        std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) {
            std::println(stderr, "FAIL: Could not open temp report file \"{}\"", tmpPath.string());
            return false;
        }
        out.write(html.data(), static_cast<std::streamsize>(html.size()));
        out.flush();
        if (!out.good()) {
            std::println(stderr, "FAIL: Failed while writing temp report file \"{}\"", tmpPath.string());
            out.close();
            std::filesystem::remove(tmpPath, ec);
            return false;
        }
    }

#ifdef _WIN32
    if (!MoveFileExA(tmpPath.string().c_str(), reportPath.string().c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::println(stderr, "FAIL: Could not replace report file \"{}\" (error {})", reportPath.string(),
                     GetLastError());
        std::filesystem::remove(tmpPath, ec);
        return false;
    }
#else
    std::filesystem::rename(tmpPath, reportPath, ec);
    if (ec) {
        std::println(stderr, "FAIL: Could not replace report file \"{}\": {}", reportPath.string(), ec.message());
        std::filesystem::remove(tmpPath, ec);
        return false;
    }
#endif

    return true;
}
