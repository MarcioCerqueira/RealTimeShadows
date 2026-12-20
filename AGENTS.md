# Repository Guidelines

- After modifying any file in `ShadowMapping/`, `ShadowVolumes/`, `SoftShadowMapping/`, `Configs/`, `OBJ/`, `tests/`, or `CMakeLists.txt`, you **must** activate and follow [.agents/skills/verify-shadow-regression/SKILL.md](.agents/skills/verify-shadow-regression/SKILL.md) to verify what was built and run the **existing** CTest runtime rendering smoke tests to ensure no regression was introduced before finishing.
- Do **not** create new automated tests unless the user explicitly asks for them — the user decides when new tests should be added.
- Do not assume untested CUDA targets passed: if `nvcc` is unavailable locally, explicitly note that `ShadowMapping_TraditionalSM` and `SoftShadowMapping_PCSS` were skipped.
- Keep `CMakeLists.txt` as the cross-platform build definition. Never commit generated artifacts in `build/`, `vcpkg_installed/`, or Visual Studio files (`*.sln`, `*.vcxproj`, etc.).
