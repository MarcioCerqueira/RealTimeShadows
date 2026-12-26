---
name: verify-shadow-regression
description: >-
  Builds the affected targets, checks clang-format formatting, runs clang-tidy
  static analysis on impacted C++ targets, and runs only the existing CTest
  runtime rendering tests impacted by the current changes, checking both visual
  quality and permissive performance budgets without creating new automated
  tests. Use whenever modifying files in src/, include/, Shaders/, Configs/,
  OBJ/, tests/, or CMakeLists.txt.
---

# Verify Shadow Regression

**Every time a technique is updated, run ALL tests for that technique (all 14 scenes in `Configs/` × all 3 resolutions `1280x720`, `1920x1080`, `3840x2160` = 42 tests per technique) and update `build/test_outputs/report.html`.** Do **NOT** run the entire 1,260-test suite for single-technique changes — filter by exact technique label `-L "^<Technique>$"` or regex `-R "<TestSuffix>$"`. Reserve the full 1,260-test suite for broad changes to shared plumbing (`GLResources.*`, `ShadowParams.h`, `Shaders/Common/`, `Mesh.*`, `SceneLoader.*`, `src/Main.cpp`, `src/AppContext.cpp`, `CMakeLists.txt`, or `tests/`).

## Visual & Performance Evaluation

By default, CTest auto-discovers all **14 scenes** in `Configs/*.txt` and expands every tested technique across **3 resolutions** (`1280x720` HD, `1920x1080` Full HD, `3840x2160` 4K) — **1,260 tests** total with OptiX (`1,176` without OptiX). (`ConservativeSMSR` remains in the app as a baseline and is excluded from CTest and `report.html`.) Override via `-DRTS_TEST_SCENES="Configs/Door.txt;Configs/YeahRight.txt"`, `-DRTS_TEST_SCENE=Configs/Door.txt`, `-DRTS_TEST_RESOLUTIONS="1280x720;1920x1080;3840x2160"`, or `-DRTS_TEST_RESOLUTION=1920x1080`.

Each test runs `RealTimeShadows` with `--technique <name> --frames <N> --width <W> --height <H> --offscreen --output build/test_outputs/<scene>/<WxH>/<png>` and validates:

1. **Visual quality (current evaluations):**
   - All tests validate image decoding, exact target dimensions (`<W>x<H>x3`), non-blank contrast (`stddev >= 5.0`), dynamic range (`max - min >= 30.0`), mean intensity (`5.0 < mean < 250.0`), and dark/lit pixel distribution (`>= 0.5%` each).
   - When built with CUDA/OptiX (`RTS_HAS_OPTIX`), `<Scene>_<WxH>_RayTracing_HardShadow` runs first per `(scene, resolution)` pair as the `RayTracingReference_<Scene>_<WxH>` fixture using inline OptiX RT-core traversal (`optixTraverse`), saving `build/test_outputs/<scene>/<WxH>/ray_tracing_hard.png`. Only **binary** hard shadow techniques (`HybridRayTracing_HardShadow`, `ShadowVolumes_HardShadow`, `TraditionalSM`, `NonConservativeSMSR`) are compared against it (enforcing **PSNR** and **SSIM** with per-scene `ShadowVolumes` floors for open/non-manifold scenes, recording **RMSE** and **DiffPixel% (>5/255)**, and generating 4× error heatmaps `diff_*.png`). Non-binary **Filtered Hard Shadows** (`BilinearPCF`, `TricubicPCF`, `VSM`, `ESM`, `EVSM`, `MSM`, `RSMSS`, `RPCFPlusSMSR`, `RPCFPlusRSMSS`, `EDTSM`) and **Soft Shadows** are evaluated independently without reference comparison.
2. **Performance (permissive resolution-aware budgets):** GPU-synchronized per-frame timing (`glFinish()` after warmup frame 0) reported via `PERF: frames=<N> medianFrameMs=<m> avgFrameMs=<a> minFrameMs=<mn> maxFrameMs=<mx> fps=<f>` and recorded in `build/test_outputs/performance_metrics.csv` (24-column schema including category, scene, width, height, luma stats, reference metrics, relative image/diff paths, and timestamp). `ValidateRenderTest` fails if `medianFrameMs` exceeds the technique's permissive budget (`maxFrameMs * RTS_PERF_BUDGET_SCALE`: HD/Full HD `500`/`750`/`10000` ms, 4K `1000`/`1500`/`40000` ms for hard/soft/accurate-soft). Pass `-DRTS_PERF_BUDGET_SCALE=0` only when explicitly benchmarking without failing on slow hardware. Always run GPU render tests serially (default `-j1`) so contention does not skew timings.
3. **HTML evaluation report:** Every `ValidateRenderTest` invocation atomically updates `build/test_outputs/report.html` (self-contained offline dashboard with resolution tabs `1280×720 (HD)` / `1920×1080 (Full HD)` / `3840×2160 (4K)`, all-scene tabs, global category/status/search filters that dynamically filter KPI cards, the **Quality vs Performance** Pareto chart, **Shadow Frame Time** bar chart with Auto/Linear/Log scale toggle including Soft Shadows, **PSNR & Error Rate** chart, **Resolution Scaling** comparison chart, 3 categorized sortable tables, error heatmaps, and an interactive split-slider/side-by-side comparison modal). You can also regenerate it on demand via `ValidateRenderTest --generate-report build/test_outputs/performance_metrics.csv build/test_outputs/report.html` or the `test-report` CMake target.

## Change-to-Test Mapping

| Modified Path | Recommended CTest Filter |
| --- | --- |
| `Shaders/HardShadows/ForwardShadow.vert`, `Shaders/HardShadows/TraditionalSMForward.frag` | `-L "^TraditionalSM$"` |
| `Shaders/HardShadows/PcfForward.frag` | `-L "^PCF$"` |
| `Shaders/HardShadows/MomentsForward.frag` | `-L "^(VSM\|ESM\|EVSM\|MSM)$"` |
| `Shaders/HardShadows/Filter/*`, `src/Filter.cpp`, `include/Filter.h` | `-L "^(VSM\|ESM\|EVSM\|MSM\|SSPCSS\|SSABSS\|SSSM\|SSRBSSM\|EDTSM)$"` |
| `Shaders/HardShadows/ShadowMap/Moments.*` | `-L "^(VSM\|EVSM\|MSM)$"` |
| `Shaders/HardShadows/ShadowMap/Exponential.*` | `-L "^ESM$"` |
| `Shaders/HardShadows/ShadowMap/ExponentialMoments.*` | `-L "^EVSM$"` |
| `Shaders/HardShadows/RBSM/ConservativeSMSR.*` | *(Excluded from CTest; build-check only)* |
| `Shaders/HardShadows/RBSM/NonConservativeSMSRForward.*` | `-L "^(NonConservativeSMSR\|RPCFPlusSMSR)$"` |
| `Shaders/HardShadows/RBSM/NonConservativeSMSR.*` | `-L "^EDTSM$"` |
| `Shaders/HardShadows/RBSM/FilteredRBSM.*` | `-L "^(RSMSS\|RPCFPlusRSMSS)$"` |
| `Shaders/RayTracing/*`, `src/RayTracingRenderer.cpp`, `include/RayTracingRenderer.h`, `include/RayTracingParams.h` | `-L "^HardShadow$"` |
| `src/HardShadowRenderer.cpp`, `include/HardShadowRenderer.h` | `-L "^ShadowMapping$"` |
| `src/ShadowVolumesRenderer.cpp`, `include/ShadowVolumesRenderer.h`, `Shaders/ShadowVolumes/Stencil/*`, `Shaders/ShadowVolumes/CC/*`, `Shaders/ShadowVolumes/PTHSV/*` | `-L "^ShadowVolumes$"` |
| `src/ZPPlusPipeline.cpp`, `include/ZPPlusPipeline.h`, `Shaders/ShadowVolumes/ZPPlus/*` | `-L "^ZPPlus$"` |
| `Shaders/SoftShadow/SoftShadow/PlausibleSoftShadow.*` (PCSS/SAVSM/VSSM/ESSM/MSSM) | `-L "^(PCSS\|SAVSM\|VSSM\|ESSM\|MSSM)$"` (or e.g. `-L "^PCSS$"` if only PCSS logic changed) |
| `Shaders/SoftShadow/SoftShadow/RBSSM.*` | `-L "^RBSSM$"` |
| `Shaders/SoftShadow/SoftShadow/AccurateSoftShadow.*` | `-L "^(MonteCarlo\|AdaptiveSampling)$"` |
| `Shaders/SoftShadow/SoftShadow/RevectorizationBasedAccurateSoftShadow.*`, `Shaders/SoftShadow/QuadTree/RevectorizationBasedReprojection.*`, `Shaders/SoftShadow/HardShadow/Discontinuity.*` | `-L "^RBAdaptiveSampling$"` |
| `Shaders/SoftShadow/QuadTree/Reprojection.*`, `Shaders/SoftShadow/QuadTree/Evaluation.*` | `-L "^(AdaptiveSampling\|RBAdaptiveSampling)$"` |
| `Shaders/SoftShadow/Moments/*`, `Shaders/SoftShadow/Exponential.*` | `-L "^(SAVSM\|VSSM\|ESSM\|MSSM\|RBSSM\|SSRBSSM)$"` |
| `Shaders/SoftShadow/HardShadow/*` | `-L "^(EDTSSM\|SSPCSS\|SSABSS\|SSSM\|SSRBSSM\|SSEDTSSM\|RBAdaptiveSampling)$"` |
| `Shaders/SoftShadow/ScreenSpace/*` | `-L "^ScreenSpaceSoftShadow$"` (or single technique, e.g. `-L "^SSEDTSSM$"`) |
| `src/Pba2DCompute.cpp`, `include/Pba2DCompute.h` | `-L "^(EDTSM\|EDTSSM\|SSEDTSSM)$"` |
| `src/SoftShadowRenderer.cpp`, `include/SoftShadowRenderer.h`, `include/QuadTreeLightSource.h`, `src/QuadTreeLightSource.cpp` | `-L "^SoftShadowMapping$"` |
| `Shaders/Common/DepthOnly.*` | `-L "^ShadowMapping$"` |
| `Shaders/Common/*`, `src/GLResources.cpp`, `include/GLResources.h`, `include/ShadowParams.h`, `src/Mesh.cpp`, `include/Mesh.h`, `src/SceneLoader.cpp`, `include/SceneLoader.h`, `src/Main.cpp`, `src/AppContext.cpp`, `include/AppContext.h`, `src/AppUtils.cpp`, `include/AppUtils.h`, `Configs/*`, `OBJ/*`, `tests/*`, `CMakeLists.txt` | Full suite (all built tests) |

Available CTest labels:
- **Scenes**: `Armadillo`, `Cylinders`, `Door`, `Dragon`, `Fence`, `QuadBot`, `Raptor`, `SanDiego`, `Sphere`, `Sponza`, `Teapot`, `TreeWithLeaves`, `TreeWithoutLeaves`, `YeahRight`.
- **Resolutions**: `HD` (`1280x720`), `FullHD` (`1920x1080`), `4K` (`3840x2160`).
- **Techniques (exact label)**: `RayTracing`, `HybridRayTracing`, `TraditionalSM`, `NonConservativeSMSR`, `ShadowVolumes`, `ZPPlus`, `BilinearPCF`, `TricubicPCF`, `VSM`, `ESM`, `EVSM`, `MSM`, `RSMSS`, `RPCFPlusSMSR`, `RPCFPlusRSMSS`, `EDTSM`, `PCSS`, `SAVSM`, `VSSM`, `ESSM`, `MSSM`, `RBSSM`, `EDTSSM`, `SSPCSS`, `SSABSS`, `SSSM`, `SSRBSSM`, `SSEDTSSM`, `MonteCarlo`, `AdaptiveSampling`, `RBAdaptiveSampling`.
- **Groups**: `RayTracing`, `ShadowMapping`, `ShadowVolumes`, `SoftShadowMapping`, `HardShadow`, `FilteredHardShadow`, `PCF`, `VSM`, `ESM`, `MSM`, `RBSM`, `EDTSM`, `PlausibleSoftShadow`, `ScreenSpaceSoftShadow`, `AccurateSoftShadow`.

## Build & Test Procedure

### Windows (Visual Studio 2022 + built-in vcpkg)

1. Configure `build/` first if it does not exist yet (or after changing `CMakeLists.txt` / `tests/CMakeLists.txt`):

   ```powershell
   $cmake = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
   $vcpkg = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\vcpkg\scripts\buildsystems\vcpkg.cmake"
   & $cmake -G "Visual Studio 17 2022" -A x64 -B build -S . -DCMAKE_TOOLCHAIN_FILE="$vcpkg"
   ```

2. Build in `Release` mode:

   ```powershell
   & $cmake --build build --config Release --parallel
   ```

   *(When modifying shared headers in `include/`, perform a clean rebuild with `/t:Rebuild` or `--clean-first` so stale `.obj` files cannot cause ABI mismatches.)*

3. Run **all tests for the impacted technique(s)** across all 14 scenes × 3 resolutions using exact `-L` labels (or `-R` regex):

   ```powershell
   $ctest = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe"
   & $ctest --test-dir build -C Release -L "^PCSS$" --output-on-failure --verbose
   ```

   Other examples:

   ```powershell
   & $ctest --test-dir build -C Release -L "^(NonConservativeSMSR|RSMSS|RPCFPlusSMSR|RPCFPlusRSMSS)$" --output-on-failure --verbose
   & $ctest --test-dir build -C Release -L "^ScreenSpaceSoftShadow$" --output-on-failure --verbose
   & $ctest --test-dir build -C Release -L "^(EDTSM|EDTSSM|SSEDTSSM)$" --output-on-failure --verbose
   & $ctest --test-dir build -C Release -L "^4K$" --output-on-failure
   ```

   *(Run without `-R`/`-L` only for broad shared changes.)*

4. **Update / verify the HTML evaluation report** (`build/test_outputs/report.html`):

   CTest updates `build/test_outputs/report.html` automatically after each test run. To rebuild it manually from the latest CSV (e.g., after cleaning or copying metrics):

   ```powershell
   .\build\tests\Release\ValidateRenderTest.exe --generate-report build/test_outputs/performance_metrics.csv build/test_outputs/report.html
   ```

   *(Or run `cmake --build build --config Release --target test-report`.)*

### Linux / macOS

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -L "^PCSS$" --output-on-failure --verbose
```

*(On headless Linux environments without a display server, prefix `ctest` with `xvfb-run -a`.)*

## Code Formatting (`clang-format`)

Formatting rules live in `.clang-format` at the repository root (with `.clang-format-ignore` excluding `include/glm/`, `RBSMinUnity/`, `build/`, and `vcpkg_installed/`). `SortIncludes` is intentionally set to `Never` so `<GL/glew.h>` always precedes `<GL/glut.h>`.

Check formatting (fails with non-zero exit code if any file needs formatting):

```powershell
cmake --build build --config Release --target format-check
```

Auto-format all project C++/CUDA files:

```powershell
cmake --build build --config Release --target format
```

## Static Analysis (`clang-tidy`)

After modifying C++ files in `src/`, `include/`, `tests/`, or `CMakeLists.txt`, run `clang-tidy` on the affected target(s)/file(s) to capture and fix defects (memory/lifetime bugs, null dereferences, uninitialized reads, unused code, performance issues, etc.). Configuration lives in `.clang-tidy` at the repository root and automatically excludes bundled `include/glm/` as well as system, vcpkg, and CUDA headers. CUDA `.cu` files (`src/EDT/`) are skipped.

### Source-to-Target Mapping

| Modified Path | Visual Studio Target (`.vcxproj`) |
| --- | --- |
| `src/Main.cpp`, `src/AppContext.cpp`, `include/AppContext.h`, `src/*Renderer.cpp`, `include/*Renderer.h`, `src/ShadowVolume.cpp`, `include/ShadowVolume.h` | `build\RealTimeShadows.vcxproj` |
| `tests/ValidateRenderTest.cpp`, `tests/ReportGenerator.cpp`, `tests/ReportGenerator.h` | `build\tests\ValidateRenderTest.vcxproj` |
| Any other file in `src/` or `include/` (excluding `include/glm/`) | `build\RealTimeShadowsCommon.vcxproj` *(plus `build\RealTimeShadows.vcxproj` if a shared header changed)* |

### Windows (Visual Studio 2022)

Run `clang-tidy` on demand against an impacted target without reconfiguring:

```powershell
$msbuild = "C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Current\Bin\amd64\MSBuild.exe"
& $msbuild build\RealTimeShadows.vcxproj /p:Configuration=Release /p:Platform=x64 "/t:SetBuildDefaultEnvironmentVariables;ClangTidy" /p:EnableClangTidyCodeAnalysis=true /nologo /v:minimal
```

*(Note the quotes around `"/t:SetBuildDefaultEnvironmentVariables;ClangTidy"` so PowerShell passes the semicolon to MSBuild and initializes the VC/SDK include environment. You can also pass `-DRTS_ENABLE_CLANG_TIDY=ON` during CMake configure to run `clang-tidy` automatically during builds.)*

### Linux / macOS / Ninja

Configure with `-DRTS_ENABLE_CLANG_TIDY=ON` and build the affected target, or run `clang-tidy` directly using the generated `build/compile_commands.json`:

```bash
clang-tidy -p build src/ShadowVolume.cpp
```

Fix all warnings introduced in modified code and any relevant high-signal findings in touched files, then re-run `format-check`, `clang-tidy`, and the impacted CTest tests.

## Verification Checklist

1. Verify the build exits with code `0` and all executed impacted CTest tests report `0 tests failed`.
2. If C++ or CUDA files (`src/`, `include/`, `tests/`, or `CMakeLists.txt`) changed, confirm `format-check` passes.
3. If C++ files (`src/`, `include/`, `tests/`, or `CMakeLists.txt`) changed, confirm `clang-tidy` was run on the impacted C++ target(s)/file(s) and any newly introduced warnings were fixed.
4. Confirm `ValidateRenderTest` prints both `PASS: Valid non-blank shadow render confirmed.` and `PASS: Performance within budget (...)` for every executed test.
5. If shaders, lighting, or rendering logic changed, visually inspect the updated PNG(s) and error heatmaps (`diff_*.png`) in `build/test_outputs/`.
6. Confirm `build/test_outputs/report.html` was updated with the latest test results (scene, performance, visual quality, and reference error metrics).
7. If `nvcc` (NVIDIA CUDA Toolkit) is not installed on the current machine, explicitly report that OptiX ray tracing was disabled (no `RayTracing_HardShadow` reference comparison).
8. Do not add new automated tests unless the user explicitly asks for them.
