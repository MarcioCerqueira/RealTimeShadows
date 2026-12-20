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

**Do NOT run the entire 29-test suite on every change.** Use CTest `-R <regex>` or `-L <label>` filters to execute only the tests affected by the files modified in the branch (e.g., editing a PCSS shader only requires running `SoftShadowMapping_PCSS`). Reserve the full suite for broad changes to shared plumbing (`Viewers/`, `Shaders/Common/`, `Scene/`, `IO/`, `src/Apps/Main.cpp`, `src/Apps/AppContext.cpp`, `CMakeLists.txt`, or `tests/`).

## Visual & Performance Evaluation

Each test runs `RealTimeShadows` with `--technique <name> --frames <N> --width 1920 --height 1080 --offscreen --output <png>` (configurable via `-DRTS_TEST_WIDTH` / `-DRTS_TEST_HEIGHT`) and validates:

1. **Visual quality (current evaluations):** Image decoding, exact target dimensions (`1920x1080x3` by default), non-blank contrast (`stddev >= 5.0`), dynamic range (`max - min >= 30.0`), mean intensity (`5.0 < mean < 250.0`), and dark/lit pixel distribution (`>= 0.5%` each).
   - *Future plan:* Formal reference-image baseline comparisons will be introduced later. For now, keep using these evaluations and visually inspect the updated PNG(s) in `build/test_outputs/` when changing shaders or rendering logic.
2. **Performance (permissive budgets):** GPU-synchronized per-frame timing (`glFinish()` after warmup frame 0) reported via `PERF: frames=<N> medianFrameMs=<m> avgFrameMs=<a> minFrameMs=<mn> maxFrameMs=<mx> fps=<f>` and recorded in `build/test_outputs/performance_metrics.csv`. `ValidateRenderTest` fails if `medianFrameMs` exceeds the technique's permissive budget (`maxFrameMs * RTS_PERF_BUDGET_SCALE`). Pass `-DRTS_PERF_BUDGET_SCALE=0` only when explicitly benchmarking without failing on slow hardware.

## Change-to-Test Mapping

| Modified Path | Recommended CTest Filter |
| --- | --- |
| `Shaders/HardShadow/Shadow.*` | `-R ShadowMapping_TraditionalSM` |
| `Shaders/HardShadow/Filter/*`, `src/Filter.cpp`, `include/Filter.h` | `-L "VSM\|ESM\|MSM\|ScreenSpaceSoftShadow\|EDTSM"` or `-R "VSM\|ESM\|EVSM\|MSM\|SSPCSS\|SSABSS\|SSSM\|SSRBSSM\|EDTSM"` |
| `Shaders/HardShadow/ShadowMap/Moments.*` | `-R "ShadowMapping_(VSM\|EVSM\|MSM)"` |
| `Shaders/HardShadow/ShadowMap/Exponential.*` | `-R "ShadowMapping_ESM"` |
| `Shaders/HardShadow/ShadowMap/ExponentialMoments.*` | `-R "ShadowMapping_EVSM"` |
| `Shaders/HardShadow/RBSM/ConservativeSMSR.*` | `-R "ShadowMapping_(ConservativeSMSR\|RPCFPlusSMSR\|EDTSM)"` |
| `Shaders/HardShadow/RBSM/NonConservativeSMSR.*` | `-R "ShadowMapping_(ConservativeSMSR\|NonConservativeSMSR\|RPCFPlusSMSR\|EDTSM)"` |
| `Shaders/HardShadow/RBSM/FilteredRBSM.*` | `-R "ShadowMapping_(RSMSS\|RPCFPlusRSMSS)"` |
| `src/Apps/HardShadowRenderer.cpp`, `include/Apps/HardShadowRenderer.h` | `-L ShadowMapping` |
| `src/Apps/ShadowVolumesRenderer.cpp`, `include/Apps/ShadowVolumesRenderer.h`, `src/ShadowVolume.cpp`, `include/ShadowVolume.h`, `Shaders/ShadowVolumes/*` | `-R ShadowVolumes_HardShadow` |
| `Shaders/SoftShadow/SoftShadow/PlausibleSoftShadow.*` (PCSS/SAVSM/VSSM/ESSM/MSSM) | `-R "SoftShadowMapping_(PCSS\|SAVSM\|VSSM\|ESSM\|MSSM)"` (or just `-R SoftShadowMapping_PCSS` if only PCSS logic changed) |
| `Shaders/SoftShadow/SoftShadow/RBSSM.*` | `-R SoftShadowMapping_RBSSM` |
| `Shaders/SoftShadow/SoftShadow/AccurateSoftShadow.*` | `-R "SoftShadowMapping_(MonteCarlo\|AdaptiveSampling)"` |
| `Shaders/SoftShadow/SoftShadow/RevectorizationBasedAccurateSoftShadow.*`, `Shaders/SoftShadow/QuadTree/RevectorizationBasedReprojection.*`, `Shaders/SoftShadow/HardShadow/Discontinuity.*` | `-R SoftShadowMapping_RBAdaptiveSampling` |
| `Shaders/SoftShadow/QuadTree/Reprojection.*`, `Shaders/SoftShadow/QuadTree/Evaluation.*` | `-R "SoftShadowMapping_(AdaptiveSampling\|RBAdaptiveSampling)"` |
| `Shaders/SoftShadow/Moments/*`, `Shaders/SoftShadow/Exponential.*` | `-R "SoftShadowMapping_(SAVSM\|VSSM\|ESSM\|MSSM\|RBSSM\|SSRBSSM)"` |
| `Shaders/SoftShadow/HardShadow/*` | `-R "SoftShadowMapping_(EDTSSM\|SSPCSS\|SSABSS\|SSSM\|SSRBSSM\|SSEDTSSM\|RBAdaptiveSampling)"` |
| `Shaders/SoftShadow/ScreenSpace/*` | `-L ScreenSpaceSoftShadow` (or single test, e.g. `-R SoftShadowMapping_SSEDTSSM`) |
| `src/EDT/*`, `include/EDT/*` | `-R "EDTSM\|EDTSSM\|SSEDTSSM"` |
| `src/Apps/SoftShadowRenderer.cpp`, `include/Apps/SoftShadowRenderer.h`, `include/Scene/LightSource/*`, `src/Scene/LightSource/*` | `-L SoftShadowMapping` |
| `Shaders/Common/*`, `src/Viewers/*`, `include/Viewers/*`, `src/Scene/Mesh.cpp`, `include/Scene/Mesh.h`, `src/IO/*`, `include/IO/*`, `src/Apps/Main.cpp`, `src/Apps/AppContext.cpp`, `include/Apps/AppContext.h`, `src/Apps/AppUtils.cpp`, `include/Apps/AppUtils.h`, `Configs/*`, `OBJ/*`, `tests/*`, `CMakeLists.txt` | Full suite (all built tests) |

Available CTest labels: `ShadowMapping`, `ShadowVolumes`, `SoftShadowMapping`, `HardShadow`, `PCF`, `VSM`, `ESM`, `MSM`, `RBSM`, `EDTSM`, `PlausibleSoftShadow`, `ScreenSpaceSoftShadow`, `AccurateSoftShadow`.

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

3. Run **only the impacted tests** using `-R` or `-L`:

   ```powershell
   $ctest = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe"
   & $ctest --test-dir build -C Release -R SoftShadowMapping_PCSS --output-on-failure --verbose
   ```

   Other examples:

   ```powershell
   & $ctest --test-dir build -C Release -R "SMSR|RSMSS|RPCF" --output-on-failure --verbose
   & $ctest --test-dir build -C Release -L ScreenSpaceSoftShadow --output-on-failure --verbose
   & $ctest --test-dir build -C Release -R "EDTSM|EDTSSM|SSEDTSSM" --output-on-failure --verbose
   ```

   *(Run without `-R`/`-L` only for broad shared changes.)*

### Linux / macOS

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -R SoftShadowMapping_PCSS --output-on-failure --verbose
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
| `src/Apps/Main.cpp`, `src/Apps/AppContext.cpp`, `include/Apps/AppContext.h`, `src/Apps/*Renderer.cpp`, `include/Apps/*Renderer.h`, `src/ShadowVolume.cpp`, `include/ShadowVolume.h` | `build\RealTimeShadows.vcxproj` |
| `tests/ValidateRenderTest.cpp` | `build\tests\ValidateRenderTest.vcxproj` |
| Any other file in `src/` or `include/` (excluding `include/glm/` and `src/EDT/`) | `build\RealTimeShadowsCommon.vcxproj` *(plus `build\RealTimeShadows.vcxproj` if a shared header changed)* |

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
5. If shaders, lighting, or rendering logic changed, visually inspect the updated PNG(s) in `build/test_outputs/`.
6. If `nvcc` (NVIDIA CUDA Toolkit) is not installed on the current machine, explicitly report that the 3 CUDA EDT tests (`ShadowMapping_EDTSM`, `SoftShadowMapping_EDTSSM`, `SoftShadowMapping_SSEDTSSM`) were skipped instead of claiming all tests passed.
7. Do not add new automated tests unless the user explicitly asks for them.
