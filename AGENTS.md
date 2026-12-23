# Repository Guidelines

- After modifying any file in `src/`, `include/`, `Shaders/`, `Configs/`, `OBJ/`, `tests/`, or `CMakeLists.txt`, you **must** activate and follow [.agents/skills/verify-shadow-regression/SKILL.md](.agents/skills/verify-shadow-regression/SKILL.md) to build affected targets, run `clang-format` checking and `clang-tidy` static analysis on impacted C++ targets, run **all** CTest tests for the updated technique(s) across **all scenes in `Configs/` and all 3 resolutions (`1280x720`, `1920x1080`, `3840x2160`)** (e.g., `ctest --test-dir build -C Release -L "^<Technique>$"`), and ensure `build/test_outputs/report.html` is updated.
- Capture and fix newly introduced `clang-tidy` warnings and relevant analyzer findings in touched C++ files, and keep project C++/CUDA code formatted according to `.clang-format` (`format-check` target or `clang-format --dry-run --Werror`).
- Do **not** create new automated tests unless the user explicitly asks for them.
- Do not assume untested OptiX ray-tracing reference runs passed: if `nvcc` (CUDA Toolkit) is unavailable locally, explicitly note that the `RayTracing_HardShadow` reference tests and PSNR/SSIM comparisons were skipped.
- Keep `CMakeLists.txt` as the cross-platform build definition. Never commit generated artifacts in `build/`, `vcpkg_installed/`, or Visual Studio files (`*.sln`, `*.vcxproj`, etc.).
