---
name: verify-shadow-regression
description: >-
  Builds the affected targets, verifies what was built, and runs the existing
  CTest runtime rendering smoke tests to check for regressions without creating
  new automated tests. Use whenever modifying files in ShadowMapping/,
  ShadowVolumes/, SoftShadowMapping/, Configs/, OBJ/, tests/, or CMakeLists.txt.
---

# Verify Shadow Regression

Always rebuild, verify what you built, and run the **existing** CTest runtime rendering smoke tests after updating any application subfolder or shared build, test, or scene asset file to ensure no regression was introduced.

Do **not** create new automated tests unless the user explicitly asks for them — the user decides when new tests should be added.

## When to Use

Run this procedure before finishing any task that edits files inside any of the paths below. Verify the changes you built and run the existing tests to catch regressions; do not add new automated tests unless explicitly requested.

- `ShadowMapping/`
- `ShadowVolumes/`
- `SoftShadowMapping/`
- `Configs/`
- `OBJ/`
- `tests/`
- `CMakeLists.txt`

## Subfolder-to-Test Mapping

| Modified Path | CTest Name | Rendered Output |
| --- | --- | --- |
| `ShadowMapping/` | `ShadowMapping_TraditionalSM` | `build/test_outputs/shadow_mapping_traditional.png` |
| `ShadowVolumes/` | `ShadowVolumes_HardShadow` | `build/test_outputs/shadow_volumes_hard.png` |
| `SoftShadowMapping/` | `SoftShadowMapping_PCSS` | `build/test_outputs/soft_shadow_mapping_pcss.png` |
| `CMakeLists.txt`, `tests/`, `Configs/`, `OBJ/` | All built targets | All outputs above |

## Build & Test Procedure

### Windows (Visual Studio 2022 + built-in vcpkg)

1. Configure `build/` first if it does not exist yet:

   ```powershell
   $cmake = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
   $vcpkg = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\vcpkg\scripts\buildsystems\vcpkg.cmake"
   & $cmake -G "Visual Studio 17 2022" -A x64 -B build -S . -DCMAKE_TOOLCHAIN_FILE="$vcpkg"
   ```

2. Build in `Release` mode:

   ```powershell
   & $cmake --build build --config Release --parallel
   ```

3. Run the CTest smoke tests (from any directory — CTest runs them from the repo root automatically):

   ```powershell
   $ctest = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe"
   & $ctest --test-dir build -C Release --output-on-failure --verbose
   ```

   To run only the test for one subfolder while iterating:

   ```powershell
   & $ctest --test-dir build -C Release -R ShadowVolumes_HardShadow --output-on-failure --verbose
   ```

### Linux / macOS

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure --verbose
```

*(On headless Linux environments without a display server, prefix `ctest` with `xvfb-run -a`.)*

## Verification Checklist

1. Verify what you built exits with code `0` and the **existing** CTest suite reports `0 tests failed`.
2. Confirm `ValidateRenderTest` prints `PASS: Valid non-blank shadow render confirmed.` for every executed test.
3. If shaders, lighting, or rendering logic changed, visually inspect the updated PNG(s) in `build/test_outputs/` (and test any changed feature/scene manually when appropriate, without adding new automated tests unless asked).
4. If `nvcc` (NVIDIA CUDA Toolkit) is not installed on the current machine, explicitly report that `ShadowMapping_TraditionalSM` and `SoftShadowMapping_PCSS` were skipped instead of claiming all tests passed.
5. Do not add new automated tests unless the user explicitly asks for them.
