# Real-Time Shadows

A collection of C++/GLSL (and CUDA) applications implementing hard and soft real-time shadow algorithms on a shared codebase, plus Unity shader includes for hard shadow anti-aliasing.

## Repository Structure

| Path | Description |
| --- | --- |
| `include/` | Consolidated C++/CUDA headers (app helpers, scene/mesh/light loaders, viewers, filters, CUDA PBA2D EDT, and bundled GLM 0.9.3.1). |
| `src/` | Consolidated C++/CUDA implementation files, including shared libraries (`RealTimeShadowsCommon`, `RealTimeShadowsEDT`) and app entry points in `src/Apps/`. |
| `Shaders/` | Consolidated GLSL shaders organized into `Common/`, `ShadowVolumes/`, `HardShadow/`, and `SoftShadow/`. |
| `RBSMinUnity/` | Unity shader includes (`UnityShadowLibrary.cginc` and `RBSM.cginc`) for hard shadow anti-aliasing (see [Unity Shaders (RBSM)](#unity-shaders-rbsm) below). |
| `tests/` | CTest runtime rendering smoke-test runner (`ValidateRenderTest`) verifying shadow image output for `ShadowMapping`, `ShadowVolumes`, and `SoftShadowMapping`. |
| `Configs/` | Scene configuration files (`.txt`) specifying meshes, textures, transforms, camera, and light positions. |
| `OBJ/` | 3D mesh assets and textures referenced by `Configs/`. See [OBJ/Acknowledgments.txt](OBJ/Acknowledgments.txt). |

## Applications & Supported Techniques

### `ShadowMapping` (Hard Shadow Mapping, OpenGL + CUDA)

A C++/GLSL/CUDA application (`src/Apps/ShadowMappingMain.cpp`) for hard shadow mapping supporting:

- Traditional Shadow Mapping
- Percentage-Closer Filtering (PCF)
- Variance Shadow Mapping (VSM)
- Exponential Shadow Mapping (ESM)
- Exponential Variance Shadow Mapping (EVSM)
- Shadow Map Silhouette Revectorization (SMSR)
- Moment Shadow Mapping (MSM)
- Revectorization-Based Shadow Mapping (RBSM)
- Euclidean Distance Transform Shadow Mapping (EDTSM, CUDA-accelerated)

### `ShadowVolumes` (Stencil Shadow Volumes, CPU/OpenGL)

A C++/GLSL application (`src/Apps/ShadowVolumesMain.cpp`) for shadow computation through traditional and stencil shadow volumes. It computes accurate ground-truth hard shadows for a given scenario (without CUDA), though it is not optimized for performance.

### `SoftShadowMapping` (Soft Shadow Mapping, OpenGL + CUDA)

A C++/GLSL/CUDA application (`src/Apps/SoftShadowMappingMain.cpp`) for soft shadow computation supporting:

- Percentage-Closer Soft Shadows (PCSS)
- Summed-Area Variance Shadow Mapping (SAVSM)
- Variance Soft Shadow Mapping (VSSM)
- Exponential Soft Shadow Mapping (ESSM)
- Moment Soft Shadow Mapping (MSSM)
- Separable Soft Shadow Mapping (SSSM)
- Screen-Space Percentage-Closer Soft Shadows (SSPCSS)
- Screen Space Anisotropic Blurred Soft Shadows (SSABSS)
- Monte Carlo and Adaptive Light Source Sampling (quadtree-based)
- Revectorization-Based Accurate Soft Shadowing (RBSSM)
- Euclidean Distance Transform Soft Shadow Mapping (EDTSSM, CUDA-accelerated)

## Unity Shaders (RBSM)

`RBSMinUnity/` provides two shader include files for hard shadow anti-aliasing in the Unity game engine (by Márcio Macedo, Almir Teixeira, Antônio Apolinário, and Karl Agüero):

- **`RBSMinUnity/UnityShadowLibrary.cginc`** — Tested in Unity 5.6.0.f3; provides anti-aliasing for spot lights. To use it, replace the original file in your Unity install directory (`\Unity\Editor\Data\CGIncludes\`) or replace only the spot light shadow portion. Back up the original file before modifying it. Developed in collaboration with Almir Teixeira.
- **`RBSMinUnity/RBSM.cginc`** — Tested in Unity 2019.2.17; provides anti-aliasing for directional lights. Call `computeShadowFromRBSM` in the fragment shader, passing the shadow coordinates as input. Developed in collaboration with [Matthieu Ostertag](http://blackfire-studio.com/).

These Unity shader files are in the public domain. If this work is useful for your research, please consider citing:

```bibtex
@inproceedings{Macedo2017,
  author={Macedo, Marcio and Teixeira, Almir and Apolinario, Antonio and Aguero, Karl},
  title={Hard Shadow Anti-Aliasing for Spot Lights in a Game Engine},
  booktitle={Proceedings of the 16th Brazilian Symposium on Computer Games and Digital Entertainment (SBGAMES)},
  year={2017},
  pages={106-115},
  doi={10.1109/SBGames.2017.00020},
  publisher={IEEE}
}
```

## Prerequisites

- **C++17 compiler** (Visual Studio 2022 / MSVC, GCC, or Clang)
- **CMake** 3.18 or newer
- **OpenGL & GLU**
- **GLEW**
- **FreeGLUT** (or GLUT)
- **OpenCV** 3.x or 4.x (`core`, `imgproc`, `imgcodecs` with PNG and JPEG support)
- **NVIDIA CUDA Toolkit** 11+ and an NVIDIA GPU *(required only for `ShadowMapping` and `SoftShadowMapping`; `ShadowVolumes` builds without CUDA)*
- **GLM 0.9.3.1** is already bundled in `include/glm/` — no separate install needed.

> **GPU / OpenGL Driver Notes**
> - `ShadowMapping` and `SoftShadowMapping` use CUDA–OpenGL interoperability and `cudaTextureObject_t`.
> - The applications use the `GL_DEPTH_COMPONENT32F_NV` texture format (`GL_NV_depth_buffer_float`), and `SoftShadowMapping` also uses `glTexStorage3D` (OpenGL 4.2+ / `GL_ARB_texture_storage`) and `GL_TEXTURE_2D_ARRAY`. An NVIDIA GPU with up-to-date OpenGL drivers is recommended.

## Installing Dependencies

### Windows (Recommended: Visual Studio 2022 + vcpkg)

The repository includes a [vcpkg.json](vcpkg.json) manifest listing `freeglut`, `glew`, and a minimal `opencv4` build (`jpeg` and `png` codecs).

1. Install **Visual Studio 2022** with the **Desktop development with C++** workload (includes MSVC, CMake, and vcpkg).
2. *(Optional, for `ShadowMapping` and `SoftShadowMapping`)* Install the **NVIDIA CUDA Toolkit** so `nvcc` is on your `PATH`.
3. When configuring CMake (below), pass the vcpkg toolchain file — either Visual Studio 2022's built-in vcpkg or your own `VCPKG_ROOT` installation. vcpkg will automatically download and build `freeglut`, `glew`, and `opencv4`.

> **Manual Windows setup (without vcpkg):** Install GLEW, FreeGLUT, and OpenCV manually and pass `-DCMAKE_PREFIX_PATH=<paths>` (and `-DOpenCV_DIR=<path-to-OpenCVConfig.cmake>`) to CMake.

### Linux (Ubuntu / Debian)

```bash
sudo apt update
sudo apt install build-essential cmake libgl1-mesa-dev libglu1-mesa-dev \
    libglew-dev freeglut3-dev libopencv-dev
```

For `ShadowMapping` and `SoftShadowMapping`, also install the [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) and ensure `nvcc` is in your `PATH`.

### macOS

```bash
brew install cmake glew freeglut opencv
```

Because CUDA is not available on modern macOS, CMake will automatically skip `ShadowMapping` and `SoftShadowMapping` and build `ShadowVolumes`.

## Building with CMake

### Windows (Visual Studio 2022 + built-in vcpkg)

Open **Developer PowerShell for VS 2022** (or PowerShell with `cmake` in `PATH`) from the repository root:

```powershell
$vcpkgToolchain = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\vcpkg\scripts\buildsystems\vcpkg.cmake"
cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE="$vcpkgToolchain"
cmake --build build --config Release
```

*(If you use a standalone vcpkg clone, replace `$vcpkgToolchain` with `"$env:VCPKG_ROOT\scripts\buildsystems\vcpkg.cmake"`.)*

Executables are written to `build\Release\ShadowVolumes.exe`, `build\Release\ShadowMapping.exe`, and `build\Release\SoftShadowMapping.exe`.

### Linux / macOS

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Executables are written to `build/ShadowVolumes`, `build/ShadowMapping`, and `build/SoftShadowMapping`.

### Building Individual Targets & CMake Options

Build only one target:

```bash
cmake --build build --config Release --target ShadowVolumes
```

Configure which targets or CUDA architectures to build:

| Option | Default | Description |
| --- | --- | --- |
| `-DBUILD_SHADOW_VOLUMES=ON\|OFF` | `ON` | Build `ShadowVolumes` (no CUDA required) |
| `-DBUILD_SHADOW_MAPPING=ON\|OFF` | `ON` | Build `ShadowMapping` (requires CUDA Toolkit) |
| `-DBUILD_SOFT_SHADOW_MAPPING=ON\|OFF` | `ON` | Build `SoftShadowMapping` (requires CUDA Toolkit) |
| `-DCMAKE_CUDA_ARCHITECTURES="75;86"` | `all-major` (CMake ≥ 3.23) | Target GPU compute capabilities for CUDA code |

If `nvcc` is not detected during configure, CMake logs a warning and builds only `ShadowVolumes`.

## Running the Applications

Each executable takes a scene configuration file as its first command-line argument and optional flags:

- `--output <image_path>` — Render frames, save the final frame to an image file (e.g., PNG), print `PERF:` timing metrics, and exit automatically.
- `--technique <name>` — Select a specific shadow technique at startup (case-insensitive; e.g., `TraditionalSM`, `ConservativeSMSR`, `PCSS`, `SSABSS`, `RBAdaptiveSampling`).
- `--frames <N>` — Number of timed frames (after 1 warmup frame) to measure before capturing `--output` (default: `5`).
- `--width <W>` / `--height <H>` — Override the render resolution in pixels (e.g., `--width 1920 --height 1080`).
- `--offscreen` — Render into a hidden offscreen framebuffer object (FBO) instead of displaying a window (requires `--output`). Avoids desktop window clamping and VSync waits.

**Run from the repository root** so relative paths inside `Configs/*.txt` (like `OBJ/Armadillo/armadillo.obj`) and `Shaders/` resolve correctly. Shaders are automatically resolved from `./Shaders/` or the source directory fallback (`RTS_SHADER_BASE_DIR`).

### Examples (from the repository root)

**Windows (PowerShell):**

```powershell
.\build\Release\ShadowMapping.exe Configs/Armadillo.txt
.\build\Release\ShadowVolumes.exe Configs/Armadillo.txt
.\build\Release\SoftShadowMapping.exe Configs/Armadillo.txt
```

**Linux / macOS:**

```bash
./build/ShadowMapping Configs/Armadillo.txt
./build/ShadowVolumes Configs/Armadillo.txt
./build/SoftShadowMapping Configs/Armadillo.txt
```

*(In Visual Studio, `VS_DEBUGGER_WORKING_DIRECTORY` is preconfigured to the repository root; pass e.g. `Configs/Armadillo.txt` as Command Arguments in the project's Debugging properties.)*

### Available Scene Configs (`Configs/`)

- `Armadillo.txt`
- `Cylinders.txt`
- `Door.txt`
- `Dragon.txt`
- `Fence.txt`
- `QuadBot.txt`
- `Raptor.txt`
- `SanDiego.txt`
- `Sphere.txt`
- `Sponza.txt`
- `Teapot.txt`
- `TreeWithLeaves.txt`
- `TreeWithoutLeaves.txt`
- `YeahRight.txt`

## Running Tests

The repository includes **29 per-technique CTest runtime rendering tests** in `tests/` (`ValidateRenderTest`) that run each built application **offscreen at 1920×1080 (Full HD)** by default (configurable via `-DRTS_TEST_WIDTH` and `-DRTS_TEST_HEIGHT`) with `--technique`, `--frames`, `--width`, `--height`, `--offscreen`, and `--output` on a scene (`Configs/Door.txt` by default), save the rendered PNG to `build/test_outputs/`, and check both:

- **Visual quality** — Image validity, exact target dimensions (`1920x1080x3` by default), non-blank contrast (`stddev`), dynamic range, mean intensity, and lit/dark distribution. *(Formal reference-image baseline comparisons are planned for the future; for now, these image-statistics evaluations are used alongside visual inspection.)*
- **Performance** — GPU-synchronized per-frame timing (`glFinish()` after 1 warmup frame), checking `medianFrameMs` against a permissive per-technique budget to tolerate minor hardware/OS flakiness while catching major regressions. Per-test metrics are also written to `build/test_outputs/performance_metrics.csv`.

Tests require an OpenGL display/GPU context (on headless Linux, wrap `ctest` with `xvfb-run -a`).

### Registered Tests & Labels

| Application | Tests | Labels |
| --- | --- | --- |
| `ShadowMapping` (13) | `ShadowMapping_TraditionalSM`, `ShadowMapping_BilinearPCF`, `ShadowMapping_TricubicPCF`, `ShadowMapping_VSM`, `ShadowMapping_ESM`, `ShadowMapping_EVSM`, `ShadowMapping_MSM`, `ShadowMapping_ConservativeSMSR`, `ShadowMapping_NonConservativeSMSR`, `ShadowMapping_RSMSS`, `ShadowMapping_RPCFPlusSMSR`, `ShadowMapping_RPCFPlusRSMSS`, `ShadowMapping_EDTSM` | `ShadowMapping`, `HardShadow`, plus `PCF`, `VSM`, `ESM`, `MSM`, `RBSM`, `EDTSM` |
| `ShadowVolumes` (1) | `ShadowVolumes_HardShadow` | `ShadowVolumes`, `HardShadow` |
| `SoftShadowMapping` (15) | Plausible: `SoftShadowMapping_PCSS`, `SoftShadowMapping_SAVSM`, `SoftShadowMapping_VSSM`, `SoftShadowMapping_ESSM`, `SoftShadowMapping_MSSM`, `SoftShadowMapping_RBSSM`, `SoftShadowMapping_EDTSSM`<br>Screen-space: `SoftShadowMapping_SSPCSS`, `SoftShadowMapping_SSABSS`, `SoftShadowMapping_SSSM`, `SoftShadowMapping_SSRBSSM`, `SoftShadowMapping_SSEDTSSM`<br>Accurate: `SoftShadowMapping_MonteCarlo`, `SoftShadowMapping_AdaptiveSampling`, `SoftShadowMapping_RBAdaptiveSampling` | `SoftShadowMapping`, plus `PlausibleSoftShadow`, `ScreenSpaceSoftShadow`, `AccurateSoftShadow` |

### Running Only Impacted Tests (Recommended)

You do **not** need to run the entire 29-test suite on every change. Filter to the tests impacted by what you modified using `-R <regex>` or `-L <label>`:

**Windows (PowerShell):**

```powershell
# Single technique (e.g., after editing PCSS)
ctest --test-dir build -C Release -R SoftShadowMapping_PCSS --output-on-failure --verbose

# Technique group (e.g., after editing SMSR / RBSM or CUDA EDT)
ctest --test-dir build -C Release -R "SMSR|RSMSS|RPCF" --output-on-failure --verbose
ctest --test-dir build -C Release -R "EDTSM|EDTSSM|SSEDTSSM" --output-on-failure --verbose

# By label (e.g., all screen-space soft shadows or all hard shadows)
ctest --test-dir build -C Release -L ScreenSpaceSoftShadow --output-on-failure
ctest --test-dir build -C Release -L HardShadow --output-on-failure

# Full suite (for broad changes to shared plumbing)
ctest --test-dir build -C Release --output-on-failure
```

**Linux / macOS:**

```bash
ctest --test-dir build -R SoftShadowMapping_PCSS --output-on-failure --verbose
ctest --test-dir build -L ScreenSpaceSoftShadow --output-on-failure
ctest --test-dir build --output-on-failure
```

### Test Configuration Options

```bash
cmake -B build -S . -DRTS_TEST_SCENE=Configs/Armadillo.txt
cmake -B build -S . -DRTS_PERF_BUDGET_SCALE=2.0   # Multiply all frame-time budgets (0 disables perf failure)
cmake -B build -S . -DBUILD_TESTING=OFF
```

## Controls

- **Right-click**: Open the context menu to switch shadow techniques, enable/disable scene/light/camera transformations, toggle light animation, adjust parameters, or print scene coordinates to the console.
- **Arrow keys / Page Up / Page Down**: Move or rotate the selected target (scene, camera, or light), or adjust shadow parameters when toggled on in the menu.
- **`Esc`**: Exit the application.
- **Additional keys in `SoftShadowMapping`**:
  - `s`: Toggle Summed-Area Table (SAT) mode
  - `k`: Print current kernel size
  - `b`: Print current blocker search size
  - `q`: Print current quadtree shadow map sample count

## References

### Papers & Books

- F. Crow. *Shadow Algorithms for Computer Graphics.* 1977. (Shadow Volumes)
- L. Williams. *Casting Curved Shadows on Curved Surfaces.* 1978. (Shadow Mapping)
- F. Crow. *Summed-Area Tables for Texture Mapping.* 1980. (Summed-Area Tables)
- L. Brotman and N. Badler. *Generating Soft Shadows with a Depth Buffer Algorithm.* 1984. (Monte Carlo Soft Shadow Volumes / Mapping)
- W. Reeves, D. Salesin, and R. Cook. *Rendering Antialiased Shadows with Depth Maps.* 1987. (Percentage-Closer Filtering)
- P. Haeberli and K. Akeley. *The Accumulation Buffer: Hardware Support for High-Quality Rendering.* 1990. (Accumulation Buffer)
- T. Saito and T. Takahashi. *Comprehensible Rendering of 3-D Shapes.* 1990. (G-Buffer)
- T. Heidmann. *Real Shadows Real Time.* 1991. (Stencil Shadow Volume)
- Y. Wang and S. Molnar. *Second-Depth Shadow Mapping.* 1994. (Rendering of back faces)
- C. Tomasi and R. Manduchi. *Bilateral Filtering for Gray and Color Images.* 1998. (Bilateral Filter)
- M. Stamminger and G. Drettakis. *Perspective Shadow Maps.* 2002. (Post-perspective shadow mapping)
- S. Brabec et al. *Practical Shadow Mapping.* 2002. (Potential shadow receivers and linear depth values)
- R. Fernando. *Percentage-Closer Soft Shadows.* 2005. (PCSS)
- T. Pham and L. van Vliet. *Separable Bilateral Filtering for Fast Video Preprocessing.* 2005. (Separable Bilateral Filter)
- J. Hensley et al. *Fast Summed-Area Table Generation and Its Applications.* 2005. (Summed-Area Tables on GPU)
- C. Sigg and M. Hadwiger. *Fast Third-Order Texture Filtering.* 2006. (Bicubic filtering)
- W. Donnelly and A. Lauritzen. *Variance Shadow Maps.* 2006. (VSM)
- G. Guennebaud et al. *Real-Time Soft Shadow Mapping by Backprojection.* 2006. (Hierarchical Shadow Map)
- A. Lauritzen. *Summed-Area Variance Shadow Maps.* 2007. (SAVSM; bias and light-bleeding reduction in VSM)
- T. Annen et al. *Exponential Shadow Maps.* 2008. (ESM)
- A. Lauritzen and M. McCool. *Layered Variance Shadow Maps.* 2008. (EVSM)
- F. Zhang et al. *Practical Cascaded Shadow Maps.* 2009. (Temporal aliasing stabilization for fitting)
- M. MohammadBagher et al. *Screen-Space Percentage-Closer Soft Shadows.* 2010. (SSPCSS; screen-space filter size)
- B. Yang et al. *Variance Soft Shadow Mapping.* 2010. (VSSM)
- T. Cao et al. *Parallel Banding Algorithm to Compute Exact Distance Transform with the GPU.* 2010. (PBA2D / Euclidean Distance Transform)
- E. Eisemann et al. *Real-Time Shadows.* 2011. (Reference book)
- Z. Zheng and S. Saito. *Screen Space Anisotropic Blurred Soft Shadows.* 2011. (SSABSS)
- M. Schwärzler et al. *Fast Accurate Soft Shadows with Adaptive Light Source Sampling.* 2012. (Adaptive Light Source Sampling)
- L. Shen et al. *Exponential Soft Shadow Mapping.* 2013. (ESSM)
- V. Boundarev. *Shadow Map Silhouette Revectorization.* 2014. (SMSR)
- C. Peters and R. Klein. *Moment Shadow Mapping.* 2015. (MSM)
- J. M. Buades et al. *Separable Soft Shadow Mapping.* 2015. (SSSM)
- C. Peters et al. *Beyond Hard Shadows: Moment Shadow Maps for Single Scattering, Soft Shadows and Translucent Occluders.* 2016. (MSSM)
- M. Macedo and A. Apolinário. *Revectorization-Based Shadow Mapping.* 2016. (RBSM)
- M. Macedo and A. Apolinário. *Revectorization-based Accurate Soft Shadow using Adaptive Area Light Source Sampling.* 2017. (RBSSM)
- M. Macedo and A. Apolinário. *Euclidean Distance Transform Shadow Mapping.* 2017. (EDTSM)
- M. Macedo and A. Apolinário. *Euclidean Distance Transform Soft Shadow Mapping.* 2017. (EDTSSM)
- M. Macedo, A. Teixeira, A. Apolinário, and K. Agüero. *Hard Shadow Anti-Aliasing for Spot Lights in a Game Engine.* SBGAMES 2017.

### Implementation Notes & Web Resources

- Gaussian blur mask weights with linear sampling: http://rastergrid.com/blog/2010/09/efficient-gaussian-blur-with-linear-sampling/
- 32-bit Exponential Shadow Mapping presentation: http://pt.slideshare.net/march1n0/probabilistic-approaches-to-shadow-maps-filtering-presentation
- VSM depth-buffer color clear note (Rob Basler via Fabien Sanglard): http://fabiensanglard.net/shadowmappingVSM/ — when the color buffer is used to store depth, clearing alpha/depth channels consistently (`glClearColor(0.0f, 0.0f, 0.0f, 1.0f)`) avoids artifacts.

### 3D Model Sources

- 3D Render Lighting Challenges (`.obj`, `.mtl`): http://www.3drender.com/challenges/
- McGuire Graphics Data (`.obj`, `.mtl`): http://graphics.cs.williams.edu/data/meshes.xml
- Additional model credits are listed in [OBJ/Acknowledgments.txt](OBJ/Acknowledgments.txt).

## License

This repository is licensed under the [MIT License](LICENSE). Bundled third-party libraries and assets (such as GLM, PBA, Nate Robins' GLM/OBJ loader, and the 3D models in `OBJ/`) retain their original licenses and attribution notices.
