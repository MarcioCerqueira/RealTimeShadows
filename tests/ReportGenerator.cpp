#include "ReportGenerator.h"

#include <algorithm>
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

constexpr size_t kLegacyColumns = 24uz;
constexpr size_t kExpectedColumns = 27uz;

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

std::string formatResolutionLabel(int width, int height) {
    if (width <= 0 || height <= 0) {
        return "Unknown";
    }
    if (width == 1280 && height == 720) {
        return "1280&times;720 (HD)";
    }
    if (width == 1920 && height == 1080) {
        return "1920&times;1080 (Full HD)";
    }
    if (width == 3840 && height == 2160) {
        return "3840&times;2160 (4K)";
    }
    return std::format("{}&times;{}", width, height);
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

bool isCCShadowVolumesRow(const ReportRow &row) noexcept {
    return row.technique == "CCShadowVolumes" || row.technique == "CCSV" || row.testName.contains("CCShadowVolumes");
}

bool isPerTriangleHSVRow(const ReportRow &row) noexcept {
    return row.technique == "PerTriangleHSV" || row.technique == "PTHSV" || row.testName.contains("PerTriangleHSV");
}

bool isZPPlusRow(const ReportRow &row) noexcept {
    return row.technique == "ZPPlus" || row.technique == "ZPass" || row.testName.contains("ZPPlus");
}

bool isShadowVolumesRow(const ReportRow &row) noexcept {
    return isCCShadowVolumesRow(row) || isPerTriangleHSVRow(row) || isZPPlusRow(row) || row.technique == "HardShadow" ||
           row.technique == "ShadowVolumes" || row.testName.contains("ShadowVolumes_");
}

std::string_view displayTechniqueName(const ReportRow &row) noexcept {
    if (isPerTriangleHSVRow(row)) {
        return "Per-Triangle HSV";
    }
    if (isCCShadowVolumesRow(row)) {
        return "CC Shadow Volumes";
    }
    if (isZPPlusRow(row)) {
        return "ZP+ Shadow Volumes";
    }
    if (isShadowVolumesRow(row)) {
        return "Shadow Volumes";
    }
    return row.technique;
}

std::string_view categoryKey(const ReportRow &row) noexcept {
    if (isHardCategory(row)) {
        return "hard";
    }
    if (isFilteredHardCategory(row)) {
        return "filtered";
    }
    return "soft";
}

std::string_view categoryLabel(const ReportRow &row) noexcept {
    if (isRayTracingRow(row)) {
        return "Reference (OptiX RT)";
    }
    if (isPerTriangleHSVRow(row)) {
        return "Hierarchical SV";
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
    if (row.technique == "LeakTracing") {
        return "#f43f5e";
    }
    if (isPerTriangleHSVRow(row)) {
        return "#06b6d4";
    }
    if (isCCShadowVolumesRow(row)) {
        return "#2dd4bf";
    }
    if (isZPPlusRow(row)) {
        return "#84cc16";
    }
    if (isShadowVolumesRow(row)) {
        return "#34d399";
    }
    if (row.technique == "TraditionalSM") {
        return "#60a5fa";
    }
    if (row.technique == "AliasFreeShadowMaps") {
        return "#e879f9";
    }
    if (row.technique == "RGSM") {
        return "#fb923c";
    }
    if (row.technique == "SPSM") {
        return "#818cf8";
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
    if (row.category == "SoftShadow") {
        if (row.technique == "MonteCarlo" || row.technique == "AdaptiveSampling" ||
            row.technique == "RBAdaptiveSampling") {
            return "#fb7185";
        }
        if (row.technique.starts_with("SS")) {
            return "#2dd4bf";
        }
        return "#a78bfa";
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

std::string formatJsonOptDouble(const std::optional<double> &val, int precision) {
    if (!val) {
        return "null";
    }
    return std::format("{:.{}f}", *val, precision);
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
        if (cols.size() != kExpectedColumns && cols.size() != kLegacyColumns) {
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
        if (cols.size() == kExpectedColumns) {
            row.preprocessMs = parseDouble(cols[24]).value_or(0.0);
            row.shadowPrepMs = parseDouble(cols[25]).value_or(0.0);
            row.renderMs = parseDouble(cols[26]).value_or(0.0);
        } else {
            row.preprocessMs = 0.0;
            row.shadowPrepMs = 0.0;
            row.renderMs = row.medianFrameMs;
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

std::string generateHtmlReport(std::span<const ReportRow> rows) {
    std::set<std::string> scenes;
    std::map<std::pair<long long, std::string>, std::pair<int, int>> resolutionOrder;
    std::string latestTimestamp;
    int totalPass = 0;
    int totalFail = 0;

    for (const ReportRow &row : rows) {
        if (row.status == "PASS") {
            totalPass++;
        } else {
            totalFail++;
        }
        scenes.insert(sceneShortLabel(row.scene));
        if (row.width > 0 && row.height > 0) {
            const auto key = std::make_pair(static_cast<long long>(row.width) * static_cast<long long>(row.height),
                                            std::format("{}x{}", row.width, row.height));
            resolutionOrder.try_emplace(key, std::make_pair(row.width, row.height));
        }
        if (row.updatedAt > latestTimestamp) {
            latestTimestamp = row.updatedAt;
        }
    }

    std::string resSummary;
    for (const auto &dims : resolutionOrder | std::views::values) {
        if (!resSummary.empty()) {
            resSummary.append(", ");
        }
        resSummary.append(formatResolutionLabel(dims.first, dims.second));
    }
    if (resSummary.empty()) {
        resSummary = "N/A";
    }

    std::string html;
    html.reserve(65'536uz + rows.size() * 512uz);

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
.nav-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 12px; }
.nav-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin-right: 4px; }
.res-tabs, .scene-tabs { display: flex; flex-wrap: wrap; gap: 8px; }
.res-tab, .scene-tab {
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--muted);
  border-radius: 10px;
  padding: 7px 14px;
  font-size: 0.86rem;
  font-weight: 600;
  cursor: pointer;
}
.res-tab:hover, .scene-tab:hover { color: #f8fafc; border-color: #475569; }
.res-tab.active { background: #1e293b; color: #fff; border-color: #38bdf8; }
.scene-tab.active { background: #1e293b; color: #fff; border-color: #f59e0b; }
.scene-tab.has-fail { border-color: rgba(248, 113, 113, 0.65); color: #fca5a5; }
.scene-tab.has-fail.active { border-color: #f87171; color: #fff; }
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
.kpi-value { font-size: 1.42rem; font-weight: 700; margin: 6px 0 4px; overflow-wrap: anywhere; }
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
.card-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
}
.card h2 { margin: 0 0 12px; font-size: 1.02rem; font-weight: 600; color: #f1f5f9; }
.card-head h2 { margin: 0; }
.chart-svg { width: 100%; height: auto; display: block; }
.chart-pt, .chart-bar { cursor: pointer; }
.chart-pt:hover circle, .chart-bar:hover rect { opacity: 1; filter: brightness(1.18); }
.empty-chart { color: var(--muted); font-size: 0.9rem; padding: 28px 12px; text-align: center; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.8rem; color: var(--muted); margin-bottom: 8px; }
.legend-item { display: inline-flex; align-items: center; gap: 6px; }
.legend-swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.controls {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin: 16px 0 18px;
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
.pill-sm { padding: 4px 9px; font-size: 0.78rem; }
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
th .sort-ind { margin-left: 4px; font-size: 0.72rem; color: #38bdf8; }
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
                            "<span class=\"chip\">Resolutions: {}</span>"
                            "<span class=\"chip\">Mode: Dynamic / Deforming Scene</span>"
                            "<span class=\"chip chip-rt\">Reference: Inline OptiX RT Cores (Binary Only)</span>"
                            "<span class=\"chip\">Updated: {}</span>"
                            "</div></div>\n",
                            scenes.size(), resSummary, latestTimestamp.empty() ? "N/A" : htmlEscape(latestTimestamp)));
    html.append(
        std::format("<div><span class=\"chip\">{} total tests &middot; <strong style=\"color:#4ade80\">{} PASS</strong>"
                    " &middot; <strong style=\"color:{}\">{} FAIL</strong></span></div></header>\n",
                    rows.size(), totalPass, totalFail > 0 ? "#f87171" : "#94a3b8", totalFail));

    html.append(
        R"HTML(<div class="nav-row"><span class="nav-label">Resolution</span><nav class="res-tabs" id="resTabs"></nav></div>
<div class="nav-row"><span class="nav-label">Scene</span><nav class="scene-tabs" id="sceneTabs"></nav></div>
<section class="controls">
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
<section class="kpi-grid" id="kpiGrid"></section>
<section class="charts-grid">
  <div class="card" id="paretoCard">
    <h2 id="paretoTitle">Quality vs Performance</h2>
    <div id="paretoBody"></div>
  </div>
  <div class="card" id="frameTimeCard">
    <div class="card-head">
      <h2 id="frameTimeTitle">Shadow Frame Time (ms)</h2>
      <div class="pill-group" id="barScaleToggle">
        <button class="pill pill-sm active" data-scale="auto">Auto</button>
        <button class="pill pill-sm" data-scale="linear">Linear</button>
        <button class="pill pill-sm" data-scale="log">Log</button>
      </div>
    </div>
    <div id="frameTimeBody"></div>
  </div>
</section>
<section class="card" id="qualityErrorCard">
  <h2 id="qualityErrorTitle">Visual Quality (PSNR) &amp; Error Rate</h2>
  <div id="qualityErrorBody"></div>
</section>
<section class="card" id="breakdownCard">
  <div class="card-head">
    <h2 id="breakdownTitle">Per-Frame Timing Breakdown (Dynamic vs. Static Estimate)</h2>
    <div class="legend">
      <span class="legend-item"><span class="legend-swatch" style="background:#f97316"></span>Pre-process (deforming mesh)</span>
      <span class="legend-item"><span class="legend-swatch" style="background:#38bdf8"></span>Shadow Prep (light-space)</span>
      <span class="legend-item"><span class="legend-swatch" style="background:#a78bfa"></span>Render &amp; Shading</span>
    </div>
  </div>
  <p style="margin:0 0 12px;font-size:0.82rem;color:#94a3b8">
    Each benchmarked frame includes per-frame pre-processing required for dynamic/deforming meshes (fixed topology):
    <strong>Total Dynamic</strong> = <strong>Pre-process</strong> (OptiX GAS refit / Shadow Volumes BVH refit / scene bounds)
    + <strong>Shadow Prep</strong> (shadow map, filter, SAT, HSM, or quadtree passes)
    + <strong>Render &amp; Shading</strong>.
    Subtract <em>Pre-process</em> to estimate static-geometry cost, or subtract <em>Pre-process + Shadow Prep</em> to estimate a fully static scene.
  </p>
  <div id="breakdownChartBody"></div>
  <div class="table-wrap" style="margin-top:14px" id="breakdownTableBody"></div>
</section>
<section class="card" id="resScalingCard">
  <div class="card-head">
    <h2 id="resScalingTitle">Resolution Scaling Comparison (HD / Full HD / 4K)</h2>
    <div class="legend" id="resScalingLegend"></div>
  </div>
  <div id="resScalingBody"></div>
</section>
<div id="tablesContainer"></div>
</div>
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
        const std::string resKey = std::format("{}x{}", r.width, r.height);
        html.append(std::format(
            "{{\"testName\":\"{}\",\"technique\":\"{}\",\"rawTechnique\":\"{}\",\"category\":\"{}\","
            "\"catKey\":\"{}\",\"catLabel\":\"{}\",\"badgeClass\":\"{}\",\"color\":\"{}\","
            "\"isRt\":{},\"isSv\":{},\"scene\":\"{}\",\"width\":{},\"height\":{},\"res\":\"{}\","
            "\"frames\":{},\"medianMs\":{:.3f},\"avgMs\":{:.3f},\"minMs\":{:.3f},\"maxMs\":{:.3f},"
            "\"fps\":{:.2f},\"budgetMs\":\"{}\",\"meanLuma\":{:.2f},\"stddevLuma\":{:.2f},"
            "\"psnr\":{},\"ssim\":{},\"rmse\":{},\"diffPct\":{},\"refImg\":\"{}\",\"diffImg\":\"{}\","
            "\"outImg\":\"{}\",\"status\":\"{}\",\"updatedAt\":\"{}\","
            "\"preMs\":{:.3f},\"shadowPrepMs\":{:.3f},\"renderMs\":{:.3f}}}{}\n",
            jsonEscape(r.testName), jsonEscape(displayTechniqueName(r)), jsonEscape(r.technique),
            jsonEscape(r.category), categoryKey(r), jsonEscape(categoryLabel(r)), categoryBadgeClass(r), pointColor(r),
            isRayTracingRow(r) ? "true" : "false", isShadowVolumesRow(r) ? "true" : "false",
            jsonEscape(sceneShortLabel(r.scene)), r.width, r.height, jsonEscape(resKey), r.frames, r.medianFrameMs,
            r.avgFrameMs, r.minFrameMs, r.maxFrameMs, r.fps, jsonEscape(r.budgetMs), r.meanLuma, r.stddevLuma,
            formatJsonOptDouble(r.psnrDb, 2), formatJsonOptDouble(r.ssim, 5), formatJsonOptDouble(r.rmse, 3),
            formatJsonOptDouble(r.diffPixelPct, 3), jsonEscape(r.referenceImage), jsonEscape(r.diffImage),
            jsonEscape(r.outputImage), jsonEscape(r.status), jsonEscape(r.updatedAt), r.preprocessMs, r.shadowPrepMs,
            r.renderMs, (i + 1uz < rows.size()) ? "," : ""));
    }

    html.append(R"HTML(];
const byTest = Object.fromEntries(ROWS.map((r, i) => [r.testName, i]));
const CAT_TITLES = {
  all: 'All Categories',
  hard: 'Binary Hard Shadows',
  filtered: 'Filtered Hard Shadows',
  soft: 'Soft Shadows'
};
const RES_COLORS = {
  '1280x720': '#38bdf8',
  '1920x1080': '#a78bfa',
  '3840x2160': '#f59e0b'
};
const FALLBACK_RES_COLORS = ['#38bdf8', '#a78bfa', '#f59e0b', '#34d399', '#fb7185'];

function escHtml(val) {
  return String(val ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function friendlyRes(resKey) {
  if (resKey === '1280x720') return '1280\u00d7720 (HD)';
  if (resKey === '1920x1080') return '1920\u00d71080 (Full HD)';
  if (resKey === '3840x2160') return '3840\u00d72160 (4K)';
  return resKey.replace('x', '\u00d7');
}

function shortRes(resKey) {
  if (resKey === '1280x720') return 'HD';
  if (resKey === '1920x1080') return 'Full HD';
  if (resKey === '3840x2160') return '4K';
  return resKey.replace('x', '\u00d7');
}

function fmtMs(ms) {
  if (!Number.isFinite(ms)) return '\u2014';
  if (ms >= 1000) return (ms / 1000).toFixed(2) + ' s';
  if (ms >= 100) return ms.toFixed(1) + ' ms';
  return ms.toFixed(3) + ' ms';
}

function fmtNum(val, digits) {
  return (val === null || val === undefined || !Number.isFinite(val)) ? '\u2014' : val.toFixed(digits);
}

const resolutions = Array.from(new Map(
  ROWS.filter(r => r.width > 0 && r.height > 0).map(r => [r.res, { res: r.res, area: r.width * r.height }])
).values()).sort((a, b) => a.area - b.area || a.res.localeCompare(b.res)).map(x => x.res);

const allScenes = Array.from(new Set(ROWS.map(r => r.scene))).sort((a, b) => a.localeCompare(b));

let activeRes = resolutions.includes('1920x1080') ? '1920x1080' : (resolutions[0] || '');
let activeScene = '';
let activeCat = 'all';
let activeStatus = 'all';
let barScaleMode = 'auto';
let visibleModalTests = [];
let modalTestList = [];
let modalPos = -1;
let modalMode = 'split';
const tableSorts = {
  hard: { col: null, asc: true },
  filtered: { col: null, asc: true },
  soft: { col: null, asc: true },
  breakdown: { col: null, asc: true }
};

function ensureValidScene() {
  const scenesAtRes = allScenes.filter(s => ROWS.some(r => r.res === activeRes && r.scene === s));
  if (!scenesAtRes.includes(activeScene)) {
    activeScene = scenesAtRes[0] || allScenes[0] || '';
  }
}

function renderResTabs() {
  const container = document.getElementById('resTabs');
  if (!resolutions.length) {
    container.innerHTML = '<span class="chip">No data</span>';
    return;
  }
  container.innerHTML = resolutions.map(res => {
    const sub = ROWS.filter(r => r.res === res);
    const fails = sub.filter(r => r.status !== 'PASS').length;
    const cls = 'res-tab' + (res === activeRes ? ' active' : '') + (fails > 0 ? ' has-fail' : '');
    const countText = fails > 0 ? (sub.length + ' \u00b7 ' + fails + ' fail') : (sub.length + ' tests');
    return '<button class="' + cls + '" data-res="' + escHtml(res) + '">' + escHtml(friendlyRes(res)) + ' (' + escHtml(countText) + ')</button>';
  }).join('');
  container.querySelectorAll('.res-tab').forEach(btn => btn.addEventListener('click', () => {
    activeRes = btn.dataset.res;
    ensureValidScene();
    renderAll();
  }));
}

function renderSceneTabs() {
  const container = document.getElementById('sceneTabs');
  const scenesAtRes = allScenes.filter(s => ROWS.some(r => r.res === activeRes && r.scene === s));
  if (!scenesAtRes.length) {
    container.innerHTML = '<span class="chip">No scenes</span>';
    return;
  }
  container.innerHTML = scenesAtRes.map(scene => {
    const sub = ROWS.filter(r => r.res === activeRes && r.scene === scene);
    const fails = sub.filter(r => r.status !== 'PASS').length;
    const cls = 'scene-tab' + (scene === activeScene ? ' active' : '') + (fails > 0 ? ' has-fail' : '');
    const countText = fails > 0 ? (sub.length + ' \u00b7 ' + fails + ' fail') : (sub.length + ' tests');
    return '<button class="' + cls + '" data-scene="' + escHtml(scene) + '">' + escHtml(scene) + ' (' + escHtml(countText) + ')</button>';
  }).join('');
  container.querySelectorAll('.scene-tab').forEach(btn => btn.addEventListener('click', () => {
    activeScene = btn.dataset.scene;
    renderAll();
  }));
}

function getFilteredRows() {
  const q = document.getElementById('searchInput').value.trim().toLowerCase();
  const sceneResRows = ROWS.filter(r => r.scene === activeScene && r.res === activeRes);
  const rtRow = sceneResRows.find(r => r.isRt) || null;
  const filteredRows = sceneResRows.filter(r => {
    const okCat = activeCat === 'all' || r.catKey === activeCat;
    const okStatus = activeStatus === 'all' || r.status === activeStatus;
    const okSearch = !q
      || r.technique.toLowerCase().includes(q)
      || r.rawTechnique.toLowerCase().includes(q)
      || r.catLabel.toLowerCase().includes(q)
      || r.testName.toLowerCase().includes(q);
    return okCat && okStatus && okSearch;
  });
  return { sceneResRows, rtRow, filteredRows, q };
}

function useLogScale(values) {
  if (barScaleMode === 'log') return true;
  if (barScaleMode === 'linear') return false;
  const pos = values.filter(v => v > 0);
  if (pos.length < 2) return false;
  const minV = Math.min(...pos);
  const maxV = Math.max(...pos);
  return maxV / Math.max(minV, 1e-6) > 25;
}

function renderKpis(filteredRows, rtRow) {
  const grid = document.getElementById('kpiGrid');
  const passCount = filteredRows.filter(r => r.status === 'PASS').length;
  const failCount = filteredRows.length - passCount;
  const hardCount = filteredRows.filter(r => r.catKey === 'hard').length;
  const fhsCount = filteredRows.filter(r => r.catKey === 'filtered').length;
  const softCount = filteredRows.filter(r => r.catKey === 'soft').length;
  const rtMs = rtRow ? rtRow.medianMs : 0;

  let html = '<div class="kpi">'
    + '<div class="kpi-label">Pass Rate (' + escHtml(activeScene) + ' &middot; ' + escHtml(shortRes(activeRes)) + ')</div>'
    + '<div class="kpi-value" style="color:' + (failCount === 0 ? '#4ade80' : '#f87171') + '">' + passCount + ' / ' + filteredRows.length + '</div>'
    + '<div class="kpi-sub">' + hardCount + ' binary &middot; ' + fhsCount + ' filtered hard &middot; ' + softCount + ' soft</div></div>';

  if (rtRow) {
    html += '<div class="kpi">'
      + '<div class="kpi-label">Inline OptiX RT Reference (' + escHtml(shortRes(activeRes)) + ')</div>'
      + '<div class="kpi-value" style="color:#fcd34d">' + escHtml(fmtMs(rtRow.medianMs)) + '</div>'
      + '<div class="kpi-sub">' + rtRow.fps.toFixed(1) + ' FPS &middot; ' + escHtml(rtRow.outImg) + '</div></div>';
  } else {
    html += '<div class="kpi">'
      + '<div class="kpi-label">Inline OptiX RT Reference</div>'
      + '<div class="kpi-value">N/A</div>'
      + '<div class="kpi-sub">No RayTracing run recorded</div></div>';
  }

  const speedCandidates = filteredRows.filter(r => !r.isRt);
  const pool = speedCandidates.length ? speedCandidates : filteredRows;
  const fastest = pool.length ? pool.reduce((best, r) => r.medianMs < best.medianMs ? r : best, pool[0]) : null;
  const fastestLabel = activeCat === 'all' ? 'Fastest Technique'
    : (activeCat === 'hard' ? 'Fastest Binary Hard Shadow'
      : (activeCat === 'filtered' ? 'Fastest Filtered Hard Shadow' : 'Fastest Soft Shadow'));
  if (fastest) {
    const sp = (rtMs > 0 && fastest.medianMs > 0 && !fastest.isRt) ? (rtMs / fastest.medianMs).toFixed(2) + 'x vs RT' : '\u2014';
    html += '<div class="kpi">'
      + '<div class="kpi-label">' + fastestLabel + '</div>'
      + '<div class="kpi-value" style="color:#34d399">' + escHtml(fastest.technique) + '</div>'
      + '<div class="kpi-sub">' + escHtml(fmtMs(fastest.medianMs)) + ' &middot; ' + fastest.fps.toFixed(1) + ' FPS &middot; ' + sp + '</div></div>';
  } else {
    html += '<div class="kpi"><div class="kpi-label">' + fastestLabel + '</div>'
      + '<div class="kpi-value">N/A</div><div class="kpi-sub">No matching techniques</div></div>';
  }

  const refRows = filteredRows.filter(r => r.psnr !== null);
  if (refRows.length) {
    const closest = refRows.reduce((best, r) => r.psnr > best.psnr ? r : best, refRows[0]);
    html += '<div class="kpi">'
      + '<div class="kpi-label">Closest Binary to OptiX RT</div>'
      + '<div class="kpi-value" style="color:#38bdf8">' + escHtml(closest.technique) + '</div>'
      + '<div class="kpi-sub">PSNR ' + fmtNum(closest.psnr, 2) + ' dB &middot; SSIM ' + fmtNum(closest.ssim, 5) + ' &middot; Err ' + fmtNum(closest.diffPct, 3) + '%</div></div>';
  } else if (filteredRows.length) {
    const times = filteredRows.map(r => r.medianMs).sort((a, b) => a - b);
    const mid = times.length % 2 === 1 ? times[(times.length - 1) / 2] : (times[times.length / 2 - 1] + times[times.length / 2]) * 0.5;
    const slowest = filteredRows.reduce((worst, r) => r.medianMs > worst.medianMs ? r : worst, filteredRows[0]);
    html += '<div class="kpi">'
      + '<div class="kpi-label">Frame Time Range (' + escHtml(CAT_TITLES[activeCat]) + ')</div>'
      + '<div class="kpi-value" style="color:#a78bfa">' + escHtml(fmtMs(mid)) + ' median</div>'
      + '<div class="kpi-sub">Slowest: ' + escHtml(slowest.technique) + ' (' + escHtml(fmtMs(slowest.medianMs)) + ' &middot; ' + slowest.fps.toFixed(1) + ' FPS)</div></div>';
  } else {
    html += '<div class="kpi"><div class="kpi-label">Frame Time Range</div>'
      + '<div class="kpi-value">N/A</div><div class="kpi-sub">No matching techniques</div></div>';
  }

  grid.innerHTML = html;
}

function renderPareto(filteredRows, rtRow) {
  const titleEl = document.getElementById('paretoTitle');
  const bodyEl = document.getElementById('paretoBody');
  const paretoRows = filteredRows.filter(r => r.psnr !== null);
  titleEl.textContent = 'Quality vs Performance Pareto \u2014 ' + CAT_TITLES[activeCat] + ' (' + shortRes(activeRes) + ')';

  if (!paretoRows.length) {
    const msg = (activeCat === 'filtered' || activeCat === 'soft')
      ? 'No OptiX RT PSNR metrics for ' + CAT_TITLES[activeCat] + ' (only binary hard shadows are compared against ray tracing).'
      : 'No matching techniques with OptiX RT reference metrics for the current filters.';
    bodyEl.innerHTML = '<div class="empty-chart">' + escHtml(msg) + '</div>';
    return;
  }

  const rtMs = (rtRow && (activeCat === 'all' || activeCat === 'hard')) ? rtRow.medianMs : 0;
  const W = 540, H = 310, padL = 56, padR = 24, padT = 22, padB = 46;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  let maxMs = rtMs > 0 ? rtMs : 1.0;
  let minPsnr = Infinity, maxPsnr = -Infinity;
  paretoRows.forEach(r => {
    maxMs = Math.max(maxMs, r.medianMs);
    minPsnr = Math.min(minPsnr, r.psnr);
    maxPsnr = Math.max(maxPsnr, r.psnr);
  });

  const xMax = Math.max(1.0, maxMs * 1.15);
  const yMin = Math.floor(Math.max(0.0, minPsnr - 2.0));
  const yMax = Math.ceil(Math.max(yMin + 5.0, maxPsnr + 2.5));
  const mapX = ms => padL + (ms / xMax) * plotW;
  const mapY = psnr => padT + plotH - ((psnr - yMin) / (yMax - yMin)) * plotH;

  let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="chart-svg" role="img" aria-label="Frame time vs PSNR Pareto chart">';
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4.0;
    const yVal = yMin + frac * (yMax - yMin);
    const y = mapY(yVal);
    svg += '<line x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y.toFixed(1) + '" stroke="#2a3346" stroke-width="1"/>';
    svg += '<text x="' + (padL - 8) + '" y="' + (y + 4).toFixed(1) + '" fill="#94a3b8" font-size="11" text-anchor="end">' + Math.round(yVal) + '</text>';
    const xVal = frac * xMax;
    const x = mapX(xVal);
    svg += '<line x1="' + x.toFixed(1) + '" y1="' + padT + '" x2="' + x.toFixed(1) + '" y2="' + (padT + plotH) + '" stroke="#2a3346" stroke-width="1"/>';
    svg += '<text x="' + x.toFixed(1) + '" y="' + (padT + plotH + 18) + '" fill="#94a3b8" font-size="11" text-anchor="middle">' + xVal.toFixed(xMax >= 100 ? 0 : 1) + '</text>';
  }

  svg += '<text x="' + (padL + plotW * 0.5) + '" y="' + (H - 8) + '" fill="#cbd5e1" font-size="11" text-anchor="middle">Median Frame Time (ms) &larr; faster</text>';
  svg += '<text x="16" y="' + (padT + plotH * 0.5) + '" fill="#cbd5e1" font-size="11" text-anchor="middle" transform="rotate(-90 16 ' + (padT + plotH * 0.5) + ')">PSNR (dB) &uarr; closer to RT</text>';

  if (rtMs > 0) {
    const rtx = mapX(rtMs);
    const rightSide = rtx > W * 0.72;
    svg += '<line x1="' + rtx.toFixed(1) + '" y1="' + padT + '" x2="' + rtx.toFixed(1) + '" y2="' + (padT + plotH) + '" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="5,4"/>';
    svg += '<text x="' + (rtx + (rightSide ? -5 : 5)).toFixed(1) + '" y="' + (padT + 12) + '" fill="#fbbf24" font-size="10" text-anchor="' + (rightSide ? 'end' : 'start') + '">RT ' + escHtml(fmtMs(rtMs)) + '</text>';
  }

  paretoRows.forEach((r, idx) => {
    const cx = mapX(r.medianMs);
    const cy = mapY(r.psnr);
    const labelLeft = cx > padL + plotW * 0.72;
    const lx = labelLeft ? cx - 9 : cx + 9;
    const ly = Math.min(padT + plotH - 4, Math.max(padT + 10, (idx % 2 === 0) ? cy - 5 : cy + 12));
    svg += '<g class="chart-pt" data-test="' + escHtml(r.testName) + '">'
      + '<title>' + escHtml(r.technique) + ': ' + fmtMs(r.medianMs) + ' | PSNR ' + fmtNum(r.psnr, 2) + ' dB | SSIM ' + fmtNum(r.ssim, 5) + ' | Err ' + fmtNum(r.diffPct, 3) + '%</title>'
      + '<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="6" fill="' + r.color + '" stroke="#0f172a" stroke-width="1.5"/>'
      + '<text x="' + lx.toFixed(1) + '" y="' + ly.toFixed(1) + '" fill="#e2e8f0" font-size="10" text-anchor="' + (labelLeft ? 'end' : 'start') + '">' + escHtml(r.technique) + '</text>'
      + '</g>';
  });

  svg += '</svg>';
  bodyEl.innerHTML = svg;
  bodyEl.querySelectorAll('.chart-pt').forEach(el => el.addEventListener('click', () => openModalByTest(el.dataset.test)));
}
)HTML");
    html.append(R"HTML(
function renderFrameTimeBars(filteredRows, rtRow) {
  const titleEl = document.getElementById('frameTimeTitle');
  const bodyEl = document.getElementById('frameTimeBody');

  if (!filteredRows.length) {
    titleEl.textContent = 'Shadow Frame Time (ms) \u2014 ' + CAT_TITLES[activeCat];
    bodyEl.innerHTML = '<div class="empty-chart">No matching techniques for the current filters.</div>';
    return;
  }

  const sorted = [...filteredRows].sort((a, b) => a.medianMs - b.medianMs);
  const values = sorted.map(r => r.medianMs);
  const isLog = useLogScale(values);
  titleEl.textContent = 'Shadow Frame Time (ms) \u2014 ' + CAT_TITLES[activeCat] + (isLog ? ' (log scale)' : '');

  const rtMs = rtRow ? rtRow.medianMs : 0;
  const minPos = Math.max(0.05, Math.min(...values.filter(v => v > 0), 0.5) * 0.5);
  const maxMs = Math.max(...values, 0.5);
  const logMin = Math.log10(minPos);
  const logMax = Math.log10(Math.max(maxMs, minPos * 10));

  const W = 540, rowH = 22, padT = 10, padB = 14, labelW = 158, valueW = 122;
  const barMaxW = W - labelW - valueW - 12;
  const H = padT + padB + sorted.length * rowH;

  let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="chart-svg" role="img" aria-label="Shadow frame time bar chart">';
  sorted.forEach((r, i) => {
    const y = padT + i * rowH;
    const norm = isLog
      ? (Math.log10(Math.max(r.medianMs, minPos)) - logMin) / Math.max(logMax - logMin, 1e-6)
      : r.medianMs / maxMs;
    const bw = Math.max(2.5, Math.min(1, norm) * barMaxW);
    const label = (rtMs > 0 && r.medianMs > 0 && !r.isRt)
      ? (fmtMs(r.medianMs) + ' (' + (rtMs / r.medianMs).toFixed(2) + 'x)')
      : fmtMs(r.medianMs);

    svg += '<g class="chart-bar" data-test="' + escHtml(r.testName) + '">'
      + '<title>' + escHtml(r.technique) + ' (' + escHtml(r.catLabel) + '): ' + fmtMs(r.medianMs) + ' (' + r.fps.toFixed(1) + ' FPS)</title>'
      + '<text x="' + (labelW - 8) + '" y="' + (y + 14) + '" fill="#cbd5e1" font-size="10.5" text-anchor="end">' + escHtml(r.technique) + '</text>'
      + '<rect x="' + labelW + '" y="' + (y + 4) + '" width="' + bw.toFixed(1) + '" height="13" rx="3" fill="' + r.color + '" opacity="0.9"/>'
      + '<text x="' + (labelW + bw + 6).toFixed(1) + '" y="' + (y + 14) + '" fill="#e2e8f0" font-size="10">' + escHtml(label) + '</text>'
      + '</g>';
  });
  svg += '</svg>';
  bodyEl.innerHTML = svg;
  bodyEl.querySelectorAll('.chart-bar').forEach(el => el.addEventListener('click', () => openModalByTest(el.dataset.test)));
}

function renderQualityError(filteredRows) {
  const titleEl = document.getElementById('qualityErrorTitle');
  const bodyEl = document.getElementById('qualityErrorBody');
  const refRows = filteredRows.filter(r => r.psnr !== null).sort((a, b) => b.psnr - a.psnr);
  titleEl.textContent = 'Visual Quality (PSNR) & Error Rate \u2014 ' + CAT_TITLES[activeCat] + ' (' + shortRes(activeRes) + ')';

  if (!refRows.length) {
    const msg = (activeCat === 'filtered' || activeCat === 'soft')
      ? 'No OptiX RT reference comparison metrics for ' + CAT_TITLES[activeCat] + '.'
      : 'No matching techniques with OptiX RT reference comparison metrics.';
    bodyEl.innerHTML = '<div class="empty-chart">' + escHtml(msg) + '</div>';
    return;
  }

  let maxPsnr = 1.0, maxErr = 0.5;
  refRows.forEach(r => {
    maxPsnr = Math.max(maxPsnr, r.psnr);
    maxErr = Math.max(maxErr, r.diffPct ?? 0);
  });

  const W = 1100, rowH = 24, padT = 26, padB = 14, labelW = 165, gap = 40;
  const halfBarArea = (W - labelW - gap - 180) * 0.5;
  const psnrX = labelW;
  const errX = labelW + halfBarArea + 80 + gap;
  const H = padT + padB + refRows.length * rowH;

  let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="chart-svg" role="img" aria-label="PSNR and error rate chart">';
  svg += '<text x="' + psnrX + '" y="16" fill="#94a3b8" font-size="11" font-weight="600">PSNR (dB) &mdash; higher is better</text>';
  svg += '<text x="' + errX + '" y="16" fill="#94a3b8" font-size="11" font-weight="600">Error Rate (pixels with max RGB diff &gt; 5) &mdash; lower is better</text>';

  refRows.forEach((r, i) => {
    const y = padT + i * rowH;
    const psnr = r.psnr;
    const err = r.diffPct ?? 0;
    const psnrW = Math.max(2, (psnr / maxPsnr) * halfBarArea);
    const errW = Math.max(2, (err / maxErr) * halfBarArea);
    svg += '<g class="chart-bar" data-test="' + escHtml(r.testName) + '">'
      + '<text x="' + (labelW - 10) + '" y="' + (y + 14) + '" fill="#cbd5e1" font-size="10.5" text-anchor="end">' + escHtml(r.technique) + '</text>'
      + '<rect x="' + psnrX + '" y="' + (y + 4) + '" width="' + psnrW.toFixed(1) + '" height="13" rx="3" fill="' + r.color + '" opacity="0.9"/>'
      + '<text x="' + (psnrX + psnrW + 6).toFixed(1) + '" y="' + (y + 14) + '" fill="#e2e8f0" font-size="10">' + psnr.toFixed(2) + ' dB</text>'
      + '<rect x="' + errX + '" y="' + (y + 4) + '" width="' + errW.toFixed(1) + '" height="13" rx="3" fill="#fb7185" opacity="0.85"/>'
      + '<text x="' + (errX + errW + 6).toFixed(1) + '" y="' + (y + 14) + '" fill="#fecdd3" font-size="10">' + err.toFixed(3) + '%</text>'
      + '</g>';
  });
  svg += '</svg>';
  bodyEl.innerHTML = svg;
  bodyEl.querySelectorAll('.chart-bar').forEach(el => el.addEventListener('click', () => openModalByTest(el.dataset.test)));
}
)HTML");
    html.append(R"HTML(
function renderBreakdown(filteredRows) {
  const titleEl = document.getElementById('breakdownTitle');
  const chartEl = document.getElementById('breakdownChartBody');
  const tableEl = document.getElementById('breakdownTableBody');

  if (!filteredRows.length) {
    titleEl.textContent = 'Per-Frame Timing Breakdown \u2014 ' + CAT_TITLES[activeCat];
    chartEl.innerHTML = '<div class="empty-chart">No matching techniques for the current filters.</div>';
    tableEl.innerHTML = '';
    return;
  }

  const sorted = [...filteredRows].sort((a, b) => a.medianMs - b.medianMs);
  const values = sorted.map(r => r.medianMs);
  const isLog = useLogScale(values);
  titleEl.textContent = 'Per-Frame Timing Breakdown (Dynamic vs. Static Estimate) \u2014 '
    + CAT_TITLES[activeCat] + ' (' + shortRes(activeRes) + (isLog ? ', log scale' : '') + ')';

  const minPos = Math.max(0.05, Math.min(...values.filter(v => v > 0), 0.5) * 0.5);
  const maxMs = Math.max(...values, 0.5);
  const logMin = Math.log10(minPos);
  const logMax = Math.log10(Math.max(maxMs, minPos * 10));

  const W = 1100, rowH = 22, padT = 10, padB = 14, labelW = 165, valueW = 210;
  const barMaxW = W - labelW - valueW - 14;
  const H = padT + padB + sorted.length * rowH;

  let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="chart-svg" role="img" aria-label="Per-frame timing breakdown stacked bar chart">';
  sorted.forEach((r, i) => {
    const y = padT + i * rowH;
    const total = Math.max(r.medianMs, 0);
    const norm = isLog
      ? (Math.log10(Math.max(total, minPos)) - logMin) / Math.max(logMax - logMin, 1e-6)
      : total / maxMs;
    const totalW = Math.max(3, Math.min(1, norm) * barMaxW);
    const denom = total > 0 ? total : 1;
    const preW = (Math.max(0, r.preMs) / denom) * totalW;
    const spW = (Math.max(0, r.shadowPrepMs) / denom) * totalW;
    const renW = Math.max(0, totalW - preW - spW);
    const pct = v => total > 0 ? ((v / total) * 100).toFixed(1) + '%' : '0.0%';

    svg += '<g class="chart-bar" data-test="' + escHtml(r.testName) + '">'
      + '<title>' + escHtml(r.technique) + ': Total ' + fmtMs(total)
      + ' | Pre-process ' + fmtMs(r.preMs) + ' (' + pct(r.preMs) + ')'
      + ' | Shadow Prep ' + fmtMs(r.shadowPrepMs) + ' (' + pct(r.shadowPrepMs) + ')'
      + ' | Render ' + fmtMs(r.renderMs) + ' (' + pct(r.renderMs) + ')</title>'
      + '<text x="' + (labelW - 10) + '" y="' + (y + 14) + '" fill="#cbd5e1" font-size="10.5" text-anchor="end">' + escHtml(r.technique) + '</text>';
    let curX = labelW;
    if (preW > 0.2) {
      svg += '<rect x="' + curX.toFixed(1) + '" y="' + (y + 4) + '" width="' + preW.toFixed(1) + '" height="13" rx="2" fill="#f97316" opacity="0.95"/>';
      curX += preW;
    }
    if (spW > 0.2) {
      svg += '<rect x="' + curX.toFixed(1) + '" y="' + (y + 4) + '" width="' + spW.toFixed(1) + '" height="13" rx="2" fill="#38bdf8" opacity="0.92"/>';
      curX += spW;
    }
    if (renW > 0.2) {
      svg += '<rect x="' + curX.toFixed(1) + '" y="' + (y + 4) + '" width="' + renW.toFixed(1) + '" height="13" rx="2" fill="#a78bfa" opacity="0.9"/>';
    }
    const label = fmtMs(total) + '  (pre ' + fmtMs(r.preMs) + ', sp ' + fmtMs(r.shadowPrepMs) + ')';
    svg += '<text x="' + (labelW + totalW + 8).toFixed(1) + '" y="' + (y + 14) + '" fill="#e2e8f0" font-size="9.5">' + escHtml(label) + '</text></g>';
  });
  svg += '</svg>';
  chartEl.innerHTML = svg;
  chartEl.querySelectorAll('.chart-bar').forEach(el => el.addEventListener('click', () => openModalByTest(el.dataset.test)));

  const cols = [
    { label: 'Technique', type: 'str', sortVal: r => r.technique },
    { label: 'Dynamic Total (ms)', type: 'num', cls: 'num', sortVal: r => r.medianMs },
    { label: 'Pre-process (ms / %)', type: 'num', cls: 'num', sortVal: r => r.preMs },
    { label: 'Shadow Prep (ms / %)', type: 'num', cls: 'num', sortVal: r => r.shadowPrepMs },
    { label: 'Render & Shading (ms / %)', type: 'num', cls: 'num', sortVal: r => r.renderMs },
    { label: 'Est. Static Geom (ms)', type: 'num', cls: 'num', sortVal: r => Math.max(0, r.medianMs - r.preMs) },
    { label: 'Est. Static Scene (ms)', type: 'num', cls: 'num', sortVal: r => r.renderMs }
  ];
  const st = tableSorts.breakdown;
  const rowsSorted = [...filteredRows];
  if (st.col !== null && cols[st.col]) {
    const col = cols[st.col];
    rowsSorted.sort((a, b) => {
      const va = col.sortVal(a);
      const vb = col.sortVal(b);
      if (col.type === 'num') return st.asc ? (va - vb) : (vb - va);
      return st.asc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
    });
  } else {
    rowsSorted.sort((a, b) => a.medianMs - b.medianMs);
  }

  let tbl = '<table data-cat="breakdown"><thead><tr>';
  cols.forEach((col, ci) => {
    const ind = (st.col === ci) ? ('<span class="sort-ind">' + (st.asc ? '&#9650;' : '&#9660;') + '</span>') : '';
    const clsAttr = col.cls ? (' class="' + col.cls + '"') : '';
    tbl += '<th' + clsAttr + ' data-col="' + ci + '">' + escHtml(col.label) + ind + '</th>';
  });
  tbl += '</tr></thead><tbody>';
  rowsSorted.forEach(r => {
    const total = Math.max(r.medianMs, 0);
    const pct = v => total > 0 ? ((v / total) * 100).toFixed(1) + '%' : '0.0%';
    const staticGeom = Math.max(0, total - r.preMs);
    tbl += '<tr data-test="' + escHtml(r.testName) + '">'
      + '<td><strong>' + escHtml(r.technique) + '</strong><span class="badge ' + r.badgeClass + '">' + escHtml(r.catLabel) + '</span></td>'
      + '<td class="num">' + total.toFixed(3) + '</td>'
      + '<td class="num">' + r.preMs.toFixed(3) + ' (' + pct(r.preMs) + ')</td>'
      + '<td class="num">' + r.shadowPrepMs.toFixed(3) + ' (' + pct(r.shadowPrepMs) + ')</td>'
      + '<td class="num">' + r.renderMs.toFixed(3) + ' (' + pct(r.renderMs) + ')</td>'
      + '<td class="num">' + staticGeom.toFixed(3) + '</td>'
      + '<td class="num">' + r.renderMs.toFixed(3) + '</td></tr>';
  });
  tbl += '</tbody></table>';
  tableEl.innerHTML = tbl;
  tableEl.querySelectorAll('tbody tr').forEach(tr => tr.addEventListener('click', () => openModalByTest(tr.dataset.test)));
  tableEl.querySelectorAll('th[data-col]').forEach(th => th.addEventListener('click', () => {
    const ci = parseInt(th.dataset.col, 10);
    if (st.col === ci) {
      st.asc = !st.asc;
    } else {
      st.col = ci;
      st.asc = ci === 0;
    }
    renderAll();
  }));
}

function renderResolutionScaling(filteredRows) {
  const card = document.getElementById('resScalingCard');
  const titleEl = document.getElementById('resScalingTitle');
  const legendEl = document.getElementById('resScalingLegend');
  const bodyEl = document.getElementById('resScalingBody');

  const sceneResolutions = resolutions.filter(res => ROWS.some(r => r.scene === activeScene && r.res === res));
  if (sceneResolutions.length < 2) {
    card.classList.add('hidden');
    return;
  }
  card.classList.remove('hidden');

  const techOrder = [...filteredRows].sort((a, b) => a.medianMs - b.medianMs).map(r => r.rawTechnique);
  if (!techOrder.length) {
    titleEl.textContent = 'Resolution Scaling Comparison \u2014 ' + activeScene;
    legendEl.innerHTML = '';
    bodyEl.innerHTML = '<div class="empty-chart">No matching techniques for the current filters.</div>';
    return;
  }

  const colorForRes = (res, idx) => RES_COLORS[res] || FALLBACK_RES_COLORS[idx % FALLBACK_RES_COLORS.length];
  legendEl.innerHTML = sceneResolutions.map((res, idx) =>
    '<span class="legend-item"><span class="legend-swatch" style="background:' + colorForRes(res, idx) + '"></span>' + escHtml(friendlyRes(res)) + '</span>'
  ).join('');

  const byTechRes = new Map();
  const allVals = [];
  ROWS.forEach(r => {
    if (r.scene !== activeScene || !techOrder.includes(r.rawTechnique)) return;
    byTechRes.set(r.rawTechnique + '|' + r.res, r);
    allVals.push(r.medianMs);
  });

  const isLog = useLogScale(allVals);
  titleEl.textContent = 'Resolution Scaling \u2014 ' + activeScene + ' (' + CAT_TITLES[activeCat] + (isLog ? ', log scale' : '') + ')';

  const minPos = Math.max(0.05, Math.min(...allVals.filter(v => v > 0), 0.5) * 0.5);
  const maxMs = Math.max(...allVals, 0.5);
  const logMin = Math.log10(minPos);
  const logMax = Math.log10(Math.max(maxMs, minPos * 10));

  const W = 1100, barH = 10, barGap = 2, groupGap = 10;
  const groupH = sceneResolutions.length * (barH + barGap) + groupGap;
  const padT = 10, padB = 14, labelW = 165, valueW = 90;
  const barMaxW = W - labelW - valueW - 14;
  const H = padT + padB + techOrder.length * groupH;

  let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="chart-svg" role="img" aria-label="Resolution scaling comparison chart">';
  techOrder.forEach((rawTech, ti) => {
    const gy = padT + ti * groupH;
    const activeRow = byTechRes.get(rawTech + '|' + activeRes);
    const displayLabel = activeRow ? activeRow.technique : rawTech;
    const midY = gy + (sceneResolutions.length * (barH + barGap)) * 0.5 + 3;
    svg += '<text x="' + (labelW - 10) + '" y="' + midY.toFixed(1) + '" fill="#cbd5e1" font-size="11" text-anchor="end">' + escHtml(displayLabel) + '</text>';
    sceneResolutions.forEach((res, ri) => {
      const r = byTechRes.get(rawTech + '|' + res);
      if (!r) return;
      const by = gy + ri * (barH + barGap);
      const norm = isLog
        ? (Math.log10(Math.max(r.medianMs, minPos)) - logMin) / Math.max(logMax - logMin, 1e-6)
        : r.medianMs / maxMs;
      const bw = Math.max(2.5, Math.min(1, norm) * barMaxW);
      svg += '<g class="chart-bar" data-test="' + escHtml(r.testName) + '">'
        + '<title>' + escHtml(displayLabel) + ' @ ' + escHtml(friendlyRes(res)) + ': ' + fmtMs(r.medianMs) + ' (' + r.fps.toFixed(1) + ' FPS)</title>'
        + '<rect x="' + labelW + '" y="' + by + '" width="' + bw.toFixed(1) + '" height="' + barH + '" rx="2" fill="' + colorForRes(res, ri) + '" opacity="0.9"/>'
        + '<text x="' + (labelW + bw + 6).toFixed(1) + '" y="' + (by + 9) + '" fill="#cbd5e1" font-size="9.5">' + escHtml(fmtMs(r.medianMs)) + '</text>'
        + '</g>';
    });
    if (ti + 1 < techOrder.length) {
      svg += '<line x1="' + labelW + '" y1="' + (gy + groupH - groupGap * 0.5).toFixed(1) + '" x2="' + (W - 20) + '" y2="' + (gy + groupH - groupGap * 0.5).toFixed(1) + '" stroke="#1e293b" stroke-width="1"/>';
    }
  });
  svg += '</svg>';
  bodyEl.innerHTML = svg;
  bodyEl.querySelectorAll('.chart-bar').forEach(el => el.addEventListener('click', () => openModalByTest(el.dataset.test)));
}

function defaultSortRows(cat, rows) {
  const copy = [...rows];
  if (cat === 'hard') {
    copy.sort((a, b) => {
      if (a.isRt !== b.isRt) return a.isRt ? -1 : 1;
      const aHas = a.psnr !== null, bHas = b.psnr !== null;
      if (aHas !== bHas) return aHas ? -1 : 1;
      if (aHas && bHas && a.psnr !== b.psnr) return b.psnr - a.psnr;
      return a.medianMs - b.medianMs;
    });
  } else {
    copy.sort((a, b) => a.medianMs - b.medianMs);
  }
  return copy;
}

function applyTableSort(cat, rows, cols) {
  const st = tableSorts[cat];
  if (!st || st.col === null || !cols[st.col]) {
    return defaultSortRows(cat, rows);
  }
  const col = cols[st.col];
  const copy = [...rows];
  copy.sort((a, b) => {
    const va = col.sortVal(a);
    const vb = col.sortVal(b);
    if (col.type === 'num') {
      return st.asc ? (va - vb) : (vb - va);
    }
    return st.asc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
  });
  return copy;
}
)HTML");
    html.append(R"HTML(
function renderTables(filteredRows, rtRow) {
  const container = document.getElementById('tablesContainer');
  const rtMs = rtRow ? rtRow.medianMs : 0;
  visibleModalTests = [];

  const sections = [
    {
      cat: 'hard',
      title: 'Hard Shadows (Binary \u2014 Compared to OptiX RT Reference)',
      cols: [
        { label: 'Technique', type: 'str', sortVal: r => r.technique },
        { label: 'Status', type: 'str', sortVal: r => r.status },
        { label: 'Median (ms)', type: 'num', cls: 'num', sortVal: r => r.medianMs },
        { label: 'Speedup vs RT', type: 'num', cls: 'num', sortVal: r => r.isRt ? 1 : ((rtMs > 0 && r.medianMs > 0) ? rtMs / r.medianMs : 0) },
        { label: 'Avg (Min\u2013Max) ms', type: 'num', cls: 'num', sortVal: r => r.avgMs },
        { label: 'FPS', type: 'num', cls: 'num', sortVal: r => r.fps },
        { label: 'PSNR (dB)', type: 'num', cls: 'num', sortVal: r => r.psnr ?? -1 },
        { label: 'SSIM', type: 'num', cls: 'num', sortVal: r => r.ssim ?? -1 },
        { label: 'RMSE', type: 'num', cls: 'num', sortVal: r => r.rmse ?? 999 },
        { label: 'Error >5 (%)', type: 'num', cls: 'num', sortVal: r => r.diffPct ?? 999 },
        { label: 'Render', type: null },
        { label: '4\u00d7 Error Map', type: null }
      ],
      rowHtml: r => {
        const sp = (rtMs > 0 && r.medianMs > 0) ? (rtMs / r.medianMs) : 0;
        const spText = (rtMs > 0 && !r.isRt && sp > 0) ? sp.toFixed(2) + 'x' : (r.isRt ? 'ref' : '\u2014');
        const diffCell = r.diffImg
          ? '<img class="thumb" loading="lazy" src="' + escHtml(r.diffImg) + '" alt="' + escHtml(r.technique) + ' error heatmap">'
          : '<span style="color:#64748b">&mdash;</span>';
        return '<tr data-test="' + escHtml(r.testName) + '">'
          + '<td><strong>' + escHtml(r.technique) + '</strong><span class="badge ' + r.badgeClass + '">' + escHtml(r.catLabel) + '</span></td>'
          + '<td class="' + (r.status === 'PASS' ? 'status-pass' : 'status-fail') + '">' + escHtml(r.status) + '</td>'
          + '<td class="num">' + r.medianMs.toFixed(3) + '</td>'
          + '<td class="num">' + spText + '</td>'
          + '<td class="num">' + r.avgMs.toFixed(3) + ' (' + r.minMs.toFixed(3) + '&ndash;' + r.maxMs.toFixed(3) + ')</td>'
          + '<td class="num">' + r.fps.toFixed(1) + '</td>'
          + '<td class="num">' + fmtNum(r.psnr, 2) + '</td>'
          + '<td class="num">' + fmtNum(r.ssim, 5) + '</td>'
          + '<td class="num">' + fmtNum(r.rmse, 3) + '</td>'
          + '<td class="num">' + (r.diffPct !== null ? r.diffPct.toFixed(3) + '%' : '\u2014') + '</td>'
          + '<td><img class="thumb" loading="lazy" src="' + escHtml(r.outImg) + '" alt="' + escHtml(r.technique) + '"></td>'
          + '<td>' + diffCell + '</td></tr>';
      }
    },
    {
      cat: 'filtered',
      title: 'Filtered Hard Shadows (Non-Binary \u2014 Not Compared to Ray Tracing)',
      cols: [
        { label: 'Technique', type: 'str', sortVal: r => r.technique },
        { label: 'Status', type: 'str', sortVal: r => r.status },
        { label: 'Median (ms)', type: 'num', cls: 'num', sortVal: r => r.medianMs },
        { label: 'Speedup vs RT', type: 'num', cls: 'num', sortVal: r => (rtMs > 0 && r.medianMs > 0) ? rtMs / r.medianMs : 0 },
        { label: 'Avg (Min\u2013Max) ms', type: 'num', cls: 'num', sortVal: r => r.avgMs },
        { label: 'FPS', type: 'num', cls: 'num', sortVal: r => r.fps },
        { label: 'Budget (ms)', type: 'num', cls: 'num', sortVal: r => parseFloat(r.budgetMs) || 0 },
        { label: 'Mean Luma', type: 'num', cls: 'num', sortVal: r => r.meanLuma },
        { label: 'Stddev Luma', type: 'num', cls: 'num', sortVal: r => r.stddevLuma },
        { label: 'Render', type: null }
      ],
      rowHtml: r => {
        const sp = (rtMs > 0 && r.medianMs > 0) ? (rtMs / r.medianMs) : 0;
        const spText = sp > 0 ? sp.toFixed(2) + 'x' : '\u2014';
        return '<tr data-test="' + escHtml(r.testName) + '">'
          + '<td><strong>' + escHtml(r.technique) + '</strong><span class="badge ' + r.badgeClass + '">' + escHtml(r.catLabel) + '</span></td>'
          + '<td class="' + (r.status === 'PASS' ? 'status-pass' : 'status-fail') + '">' + escHtml(r.status) + '</td>'
          + '<td class="num">' + r.medianMs.toFixed(3) + '</td>'
          + '<td class="num">' + spText + '</td>'
          + '<td class="num">' + r.avgMs.toFixed(3) + ' (' + r.minMs.toFixed(3) + '&ndash;' + r.maxMs.toFixed(3) + ')</td>'
          + '<td class="num">' + r.fps.toFixed(1) + '</td>'
          + '<td class="num">' + escHtml(r.budgetMs) + '</td>'
          + '<td class="num">' + r.meanLuma.toFixed(2) + '</td>'
          + '<td class="num">' + r.stddevLuma.toFixed(2) + '</td>'
          + '<td><img class="thumb" loading="lazy" src="' + escHtml(r.outImg) + '" alt="' + escHtml(r.technique) + '"></td></tr>';
      }
    },
    {
      cat: 'soft',
      title: 'Soft Shadows',
      cols: [
        { label: 'Technique', type: 'str', sortVal: r => r.technique },
        { label: 'Status', type: 'str', sortVal: r => r.status },
        { label: 'Median (ms)', type: 'num', cls: 'num', sortVal: r => r.medianMs },
        { label: 'Avg (Min\u2013Max) ms', type: 'num', cls: 'num', sortVal: r => r.avgMs },
        { label: 'FPS', type: 'num', cls: 'num', sortVal: r => r.fps },
        { label: 'Budget (ms)', type: 'num', cls: 'num', sortVal: r => parseFloat(r.budgetMs) || 0 },
        { label: 'Mean Luma', type: 'num', cls: 'num', sortVal: r => r.meanLuma },
        { label: 'Stddev Luma', type: 'num', cls: 'num', sortVal: r => r.stddevLuma },
        { label: 'Render', type: null }
      ],
      rowHtml: r => '<tr data-test="' + escHtml(r.testName) + '">'
        + '<td><strong>' + escHtml(r.technique) + '</strong><span class="badge badge-soft">Soft Shadow</span></td>'
        + '<td class="' + (r.status === 'PASS' ? 'status-pass' : 'status-fail') + '">' + escHtml(r.status) + '</td>'
        + '<td class="num">' + r.medianMs.toFixed(3) + '</td>'
        + '<td class="num">' + r.avgMs.toFixed(3) + ' (' + r.minMs.toFixed(3) + '&ndash;' + r.maxMs.toFixed(3) + ')</td>'
        + '<td class="num">' + r.fps.toFixed(1) + '</td>'
        + '<td class="num">' + escHtml(r.budgetMs) + '</td>'
        + '<td class="num">' + r.meanLuma.toFixed(2) + '</td>'
        + '<td class="num">' + r.stddevLuma.toFixed(2) + '</td>'
        + '<td><img class="thumb" loading="lazy" src="' + escHtml(r.outImg) + '" alt="' + escHtml(r.technique) + '"></td></tr>'
    }
  ];

  let out = '';
  sections.forEach(sec => {
    if (activeCat !== 'all' && activeCat !== sec.cat) return;
    const secRows = applyTableSort(sec.cat, filteredRows.filter(r => r.catKey === sec.cat), sec.cols);
    const st = tableSorts[sec.cat];
    out += '<section class="card"><h2>' + escHtml(sec.title) + ' (' + secRows.length + ')</h2>';
    if (!secRows.length) {
      out += '<div class="empty-chart">No matching rows in this category.</div></section>';
      return;
    }
    out += '<div class="table-wrap"><table data-cat="' + sec.cat + '"><thead><tr>';
    sec.cols.forEach((col, ci) => {
      const ind = (st.col === ci) ? ('<span class="sort-ind">' + (st.asc ? '&#9650;' : '&#9660;') + '</span>') : '';
      const clsAttr = col.cls ? (' class="' + col.cls + '"') : '';
      const colAttr = col.type ? (' data-col="' + ci + '"') : '';
      out += '<th' + clsAttr + colAttr + '>' + escHtml(col.label) + ind + '</th>';
    });
    out += '</tr></thead><tbody>';
    secRows.forEach(r => {
      visibleModalTests.push(r.testName);
      out += sec.rowHtml(r);
    });
    out += '</tbody></table></div></section>';
  });

  container.innerHTML = out;
  container.querySelectorAll('tbody tr').forEach(tr => tr.addEventListener('click', () => openModalByTest(tr.dataset.test)));
  container.querySelectorAll('th[data-col]').forEach(th => th.addEventListener('click', () => {
    const cat = th.closest('table').dataset.cat;
    const ci = parseInt(th.dataset.col, 10);
    const st = tableSorts[cat];
    if (st.col === ci) {
      st.asc = !st.asc;
    } else {
      st.col = ci;
      st.asc = ci <= 1;
    }
    renderAll();
  }));
}

function renderAll() {
  renderResTabs();
  renderSceneTabs();
  const { rtRow, filteredRows } = getFilteredRows();
  renderKpis(filteredRows, rtRow);
  renderPareto(filteredRows, rtRow);
  renderFrameTimeBars(filteredRows, rtRow);
  renderQualityError(filteredRows);
  renderBreakdown(filteredRows);
  renderResolutionScaling(filteredRows);
  renderTables(filteredRows, rtRow);
}

function renderModal() {
  if (modalPos < 0 || modalPos >= modalTestList.length) return;
  const testName = modalTestList[modalPos];
  const r = ROWS[byTest[testName]];
  if (!r) return;
  const hasRef = Boolean(r.refImg && r.diffImg);
  document.getElementById('modalTitle').textContent = r.technique + ' (' + r.scene + ' \u2014 ' + friendlyRes(r.res) + ')';
  document.getElementById('modalModes').classList.toggle('hidden', !hasRef);
  let metrics = r.status + ' | ' + r.catLabel + ' | Median ' + r.medianMs.toFixed(3) + ' ms (' + r.fps.toFixed(1) + ' FPS)'
    + ' [Pre ' + r.preMs.toFixed(3) + ' + ShadowPrep ' + r.shadowPrepMs.toFixed(3) + ' + Render ' + r.renderMs.toFixed(3) + ' ms]';
  if (r.psnr !== null) {
    metrics += ' | PSNR ' + r.psnr.toFixed(2) + ' dB | SSIM ' + r.ssim.toFixed(5) + ' | RMSE ' + r.rmse.toFixed(3) + ' | Err(>5) ' + r.diffPct.toFixed(3) + '%';
  } else {
    metrics += ' | Mean luma ' + r.meanLuma.toFixed(2) + ' | Stddev ' + r.stddevLuma.toFixed(2);
  }
  document.getElementById('modalMetrics').textContent = metrics;
  const body = document.getElementById('modalBody');
  if (!hasRef) {
    body.innerHTML = '<div class="side-grid"><figure><img src="' + escHtml(r.outImg) + '" alt="' + escHtml(r.technique) + '"><figcaption>' + escHtml(r.technique) + ' (' + escHtml(r.scene) + ' \u2014 ' + escHtml(friendlyRes(r.res)) + ')</figcaption></figure></div>';
    return;
  }
  if (modalMode === 'diff') {
    body.innerHTML = '<div class="side-grid"><figure><img src="' + escHtml(r.diffImg) + '" alt="Error heatmap"><figcaption>4&times; Amplified Error Heatmap vs ' + escHtml(r.refImg) + '</figcaption></figure></div>';
  } else if (modalMode === 'side') {
    body.innerHTML = '<div class="side-grid">'
      + '<figure><img src="' + escHtml(r.outImg) + '" alt="' + escHtml(r.technique) + '"><figcaption>' + escHtml(r.technique) + '</figcaption></figure>'
      + '<figure><img src="' + escHtml(r.refImg) + '" alt="Reference"><figcaption>OptiX Reference (' + escHtml(r.refImg) + ')</figcaption></figure>'
      + '<figure><img src="' + escHtml(r.diffImg) + '" alt="Error heatmap"><figcaption>4&times; Error Heatmap</figcaption></figure></div>';
  } else {
    body.innerHTML = '<div class="split-stage">'
      + '<img src="' + escHtml(r.refImg) + '" alt="Reference">'
      + '<img id="splitTop" src="' + escHtml(r.outImg) + '" style="clip-path:inset(0 50% 0 0)" alt="' + escHtml(r.technique) + '">'
      + '<div class="split-divider" id="splitLine" style="left:50%"></div>'
      + '<div class="split-label" style="left:10px">' + escHtml(r.technique) + '</div>'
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

function openModalByTest(testName) {
  if (!(testName in byTest)) return;
  const idx = visibleModalTests.indexOf(testName);
  if (idx >= 0) {
    modalTestList = visibleModalTests;
    modalPos = idx;
  } else {
    modalTestList = [testName];
    modalPos = 0;
  }
  document.getElementById('modal').classList.remove('hidden');
  renderModal();
}

document.querySelectorAll('#catFilters .pill').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('#catFilters .pill').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  activeCat = btn.dataset.cat;
  renderAll();
}));
document.querySelectorAll('#statusFilters .pill').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('#statusFilters .pill').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  activeStatus = btn.dataset.status;
  renderAll();
}));
document.querySelectorAll('#barScaleToggle .pill').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('#barScaleToggle .pill').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  barScaleMode = btn.dataset.scale;
  renderAll();
}));
document.getElementById('searchInput').addEventListener('input', renderAll);

document.querySelectorAll('#modalModes .pill').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('#modalModes .pill').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  modalMode = btn.dataset.mode;
  renderModal();
}));
document.getElementById('modalClose').addEventListener('click', () => document.getElementById('modal').classList.add('hidden'));
document.getElementById('modal').addEventListener('click', e => { if (e.target.id === 'modal') e.target.classList.add('hidden'); });
document.getElementById('modalPrev').addEventListener('click', () => {
  if (!modalTestList.length) return;
  modalPos = (modalPos - 1 + modalTestList.length) % modalTestList.length;
  renderModal();
});
document.getElementById('modalNext').addEventListener('click', () => {
  if (!modalTestList.length) return;
  modalPos = (modalPos + 1) % modalTestList.length;
  renderModal();
});
window.addEventListener('keydown', e => {
  if (document.getElementById('modal').classList.contains('hidden')) return;
  if (e.key === 'Escape') document.getElementById('modal').classList.add('hidden');
  if (e.key === 'ArrowLeft' && modalTestList.length) {
    modalPos = (modalPos - 1 + modalTestList.length) % modalTestList.length;
    renderModal();
  }
  if (e.key === 'ArrowRight' && modalTestList.length) {
    modalPos = (modalPos + 1) % modalTestList.length;
    renderModal();
  }
});

ensureValidScene();
renderAll();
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
