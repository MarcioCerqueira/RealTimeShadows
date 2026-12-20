# Repository Guidelines

- After modifying any file in `src/`, `include/`, `Shaders/`, `Configs/`, `OBJ/`, `tests/`, or `CMakeLists.txt`, you **must** activate and follow [.agents/skills/verify-shadow-regression/SKILL.md](.agents/skills/verify-shadow-regression/SKILL.md) to build affected targets, run `clang-tidy` static analysis on impacted C++ targets, and run only the impacted existing CTest tests.
- Capture and fix newly introduced `clang-tidy` warnings and relevant analyzer findings in touched C++ files.
- Do **not** create new automated tests unless the user explicitly asks for them.
- Do not assume untested CUDA targets passed: if `nvcc` is unavailable locally, explicitly note that `ShadowMapping_*` and `SoftShadowMapping_*` tests were skipped.
- Keep `CMakeLists.txt` as the cross-platform build definition. Never commit generated artifacts in `build/`, `vcpkg_installed/`, or Visual Studio files (`*.sln`, `*.vcxproj`, etc.).
