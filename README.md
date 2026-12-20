# Real-Time Shadows

A collection of C++/GLSL (and CUDA) applications implementing hard and soft real-time shadow algorithms, plus Unity shader files for hard shadow anti-aliasing.

## Repository Structure

| Path | Description |
| --- | --- |
| `ShadowMapping/` | Hard shadow mapping techniques (Traditional SM, PCF, VSM, ESM, EVSM, MSM, SMSR, RBSM, and CUDA-accelerated EDTSM). See [ShadowMapping/ReadMe.txt](ShadowMapping/ReadMe.txt). |
| `ShadowVolumes/` | Stencil shadow volumes for ground-truth hard shadows (no CUDA required). See [ShadowVolumes/ReadMe.txt](ShadowVolumes/ReadMe.txt). |
| `SoftShadowMapping/` | Soft shadow mapping techniques (PCSS, SAVSM, VSSM, ESSM, MSSM, SSSM, SSABSS, SSPCSS, adaptive light source sampling, RBSSM, and CUDA-accelerated EDTSSM). See [SoftShadowMapping/ReadMe.txt](SoftShadowMapping/ReadMe.txt). |
| `RBSMinUnity/` | Unity shader includes (`UnityShadowLibrary.cginc` and `RBSM.cginc`) for hard shadow anti-aliasing. See [RBSMinUnity/README.md](RBSMinUnity/README.md). |
| `tests/` | CTest runtime rendering smoke-test runner (`ValidateRenderTest`) verifying shadow image output for `ShadowMapping`, `ShadowVolumes`, and `SoftShadowMapping`. |
| `Configs/` | Scene configuration files (`.txt`) specifying meshes, textures, transforms, camera, and light positions. |
| `OBJ/` | 3D mesh assets and textures referenced by `Configs/`. See [OBJ/Acknowledgments.txt](OBJ/Acknowledgments.txt). |

## Prerequisites

- **C++17 compiler** (Visual Studio 2022 / MSVC, GCC, or Clang)
- **CMake** 3.18 or newer
- **OpenGL & GLU**
- **GLEW**
- **FreeGLUT** (or GLUT)
- **OpenCV** 3.x or 4.x (`core`, `imgproc`, `imgcodecs` with PNG and JPEG support)
- **NVIDIA CUDA Toolkit** 11+ or 12+ and an NVIDIA GPU *(required only for `ShadowMapping` and `SoftShadowMapping`; `ShadowVolumes` builds without CUDA)*
- **GLM 0.9.3.1** is already bundled inside each app's `include/glm/` directory — no separate install needed.

> **GPU / OpenGL Driver Notes**
> - `ShadowMapping` and `SoftShadowMapping` use CUDA–OpenGL interoperability and `cudaTextureObject_t` (compatible with CUDA 5 through CUDA 12+).
> - The applications use the `GL_DEPTH_COMPONENT32F_NV` texture format (`GL_NV_depth_buffer_float`), and `SoftShadowMapping` also uses `glTexStorage3D` (OpenGL 4.2+ / `GL_ARB_texture_storage`) and `GL_TEXTURE_2D_ARRAY`. An NVIDIA GPU with up-to-date OpenGL drivers is recommended.

## Installing Dependencies

### Windows (Recommended: Visual Studio 2022 + vcpkg)

The repository includes a [vcpkg.json](vcpkg.json) manifest listing `freeglut`, `glew`, and a minimal `opencv4` build (`jpeg` and `png` codecs).

1. Install **Visual Studio 2022** with the **Desktop development with C++** workload (includes MSVC, CMake, and vcpkg).
2. *(Optional, for `ShadowMapping` and `SoftShadowMapping`)* Install the **NVIDIA CUDA Toolkit** (11.x or 12.x) so `nvcc` is on your `PATH`.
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

Each executable takes a scene configuration file as its first command-line argument and an optional `--output <image_path>` flag to render a frame, save it to an image file (e.g., PNG), and exit automatically. **Run from the repository root** so relative paths inside `Configs/*.txt` (like `OBJ/Armadillo/armadillo.obj`) resolve correctly. Shaders are automatically resolved from `./Shaders/`, `<AppDir>/Shaders/`, or the absolute source directory fallback.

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

The repository includes CTest runtime rendering smoke tests in `tests/` that run each built application with `--output` on a scene (`Configs/Door.txt` by default), save the rendered PNG to `build/test_outputs/`, and verify that the image is valid, non-blank, and contains contrast between lit and shadowed regions:

- `ShadowMapping_TraditionalSM` — Hard shadows with Traditional Shadow Mapping (`build/test_outputs/shadow_mapping_traditional.png`)
- `ShadowVolumes_HardShadow` — Hard shadows with Stencil Shadow Volumes (`build/test_outputs/shadow_volumes_hard.png`)
- `SoftShadowMapping_PCSS` — Soft shadows with PCSS (`build/test_outputs/soft_shadow_mapping_pcss.png`)

Tests require an OpenGL display/GPU context (on headless Linux, wrap `ctest` with `xvfb-run -a`).

**Windows (PowerShell):**

```powershell
ctest --test-dir build -C Release --output-on-failure
```

**Linux / macOS:**

```bash
ctest --test-dir build --output-on-failure
```

To test with a different scene or disable test target generation:

```bash
cmake -B build -S . -DRTS_TEST_SCENE=Configs/Armadillo.txt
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

## License

This repository is licensed under the [MIT License](LICENSE). Bundled third-party libraries and assets (such as GLM, PBA, and the 3D models in `OBJ/`) retain their original licenses and attribution notices.
