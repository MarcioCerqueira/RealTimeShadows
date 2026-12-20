# Repository Guidelines

- After modifying any file in `src/`, `include/`, `Shaders/`, `Configs/`, `OBJ/`, `tests/`, or `CMakeLists.txt`, you **must** activate and follow [.agents/skills/verify-shadow-regression/SKILL.md](.agents/skills/verify-shadow-regression/SKILL.md) to build the affected targets and run **only the existing CTest tests impacted by the changes in your branch** (do not run the full 29-test suite every time unless broad shared code changed).
- Tests validate both **visual quality** (currently via image-statistics evaluations; formal reference-image baseline comparisons will be introduced in the future) and **performance** (via GPU-synchronized `medianFrameMs` against permissive per-technique budgets).
- Do **not** create new automated tests unless the user explicitly asks for them — the user decides when new tests should be added.
- Do not assume untested CUDA targets passed: if `nvcc` is unavailable locally, explicitly note that `ShadowMapping_*` and `SoftShadowMapping_*` tests were skipped.
- Keep `CMakeLists.txt` as the cross-platform build definition. Never commit generated artifacts in `build/`, `vcpkg_installed/`, or Visual Studio files (`*.sln`, `*.vcxproj`, etc.).
