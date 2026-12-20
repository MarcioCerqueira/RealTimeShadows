# Repository Guidelines

- After modifying any file in `src/`, `include/`, `Shaders/`, `Configs/`, `OBJ/`, `tests/`, or `CMakeLists.txt`, you **must** activate and follow [.agents/skills/verify-shadow-regression/SKILL.md](.agents/skills/verify-shadow-regression/SKILL.md) to build affected targets, run `clang-format` checking and `clang-tidy` static analysis on impacted C++ targets, and run only the impacted existing CTest tests.
- Capture and fix newly introduced `clang-tidy` warnings and relevant analyzer findings in touched C++ files, and keep project C++/CUDA code formatted according to `.clang-format` (`format-check` target or `clang-format --dry-run --Werror`).
- Do **not** create new automated tests unless the user explicitly asks for them.
- Do not assume untested CUDA techniques passed: if `nvcc` is unavailable locally, explicitly note that the 3 CUDA EDT tests (`ShadowMapping_EDTSM`, `SoftShadowMapping_EDTSSM`, `SoftShadowMapping_SSEDTSSM`) were skipped.
- Keep `CMakeLists.txt` as the cross-platform build definition. Never commit generated artifacts in `build/`, `vcpkg_installed/`, or Visual Studio files (`*.sln`, `*.vcxproj`, etc.).
