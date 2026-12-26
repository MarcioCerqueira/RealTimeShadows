# Real-Time Shadows

A unified C++/GLSL application implementing hard and soft real-time shadow algorithms on OpenGL 4.5 Core Profile (with GLSL 450 compute shaders), plus Unity shader includes for hard shadow anti-aliasing.

## Repository Structure

| Path | Description |
| --- | --- |
| `include/` | Consolidated C++ headers (app context/renderers, scene/mesh/light loaders, viewers, and compute-shader PBA2D EDT). |
| `src/` | Consolidated C++ implementation files, including the shared library (`RealTimeShadowsCommon`) and the unified application. |
| `Shaders/` | Consolidated GLSL 450 core shaders organized into `Common/`, `ShadowVolumes/` (`Stencil/`, `CC/`, `PTHSV/`), `HardShadows/`, `SoftShadow/`, and `EDT/`, plus optional OptiX ray-tracing shaders in `RayTracing/`. |
| `RBSMinUnity/` | Unity shader includes (`UnityShadowLibrary.cginc` and `RBSM.cginc`) for hard shadow anti-aliasing (see [Unity Shaders (RBSM)](#unity-shaders-rbsm) below). |
| `tests/` | CTest runtime rendering tests (`ValidateRenderTest`) verifying shadow image output, performance budgets, and OptiX reference quality metrics (PSNR/SSIM/RMSE/DiffPixel%) for hard shadows. |
| `Configs/` | Scene configuration files (`.txt`) specifying meshes, textures, transforms, camera, and light positions. |
| `OBJ/` | 3D mesh assets and textures referenced by `Configs/`. See [OBJ/Acknowledgments.txt](OBJ/Acknowledgments.txt). |

## Application & Supported Techniques

### `RealTimeShadows` (Unified App: Shadow Volumes + Hard & Soft Shadow Mapping)

A single C++/GLSL application (`src/Main.cpp`) that lazily initializes each shadow pipeline and supports switching techniques at startup (`--technique`) or interactively via the right-click context menu:

#### Ray Tracing (`RayTracingRenderer`, optional NVIDIA OptiX 9.1)

- OptiX Ray-Traced Hard Shadows — Pure RT (`RayTracing` / alias `OptiX`) — pure inline hardware RT-core ray tracing (`optixTraverse` for both primary and shadow rays) with precomputed pinhole ray generation, 16-byte `float4`-packed vertex attributes, deferred color/UV loads after shadow traversal, pinned host launch parameters, inline PTX RGBA8 surface stores, and zero-PBO direct surface writes via OpenGL/CUDA External Memory & External Semaphores (`GL_EXT_memory_object` / `GL_EXT_semaphore` without `ALLOW_SIMULTANEOUS_ACCESS`, with direct-to-FBO `cudaGraphicsGLRegisterImage` fallback). Note: OptiX SER (`optixReorder`) was benchmarked on Blackwell and omitted for uniform single-shader hard shadows because it added net overhead without shader divergence. Used as the objective visual quality and performance reference for binary hard shadows.
- Hybrid Raster + OptiX Ray-Traced Shadows (`HybridRayTracing` / alias `HybridRT`) — **shadow-map-guided edge-only hybrid ray tracing** (Hertel et al. 2009; Chan & Durand 2004): (1) renders a `2048×2048` `GL_DEPTH_COMPONENT32F` shadow map, (2) runs a camera depth pre-pass + `early_fragment_tests` forward classification/shading pass using hole-free 4-tap bilinear receiver-plane depth-slope PCF to resolve coherent lit/shadowed interiors directly in OpenGL while using warp-level `GL_KHR_shader_subgroup_ballot` compaction (with per-pixel atomic fallback) to emit compact 16-byte shadow rays (`float4(origin, tmin)`) and packed pixel colors into a shared linear buffer, (3) launches a compacted 1D strided shadow-only OptiX kernel (`TERMINATE_ON_FIRST_HIT`), and (4) resolves only lit boundary pixels directly into `ctx.outputFBO` via `glDrawArraysIndirect(GL_POINTS)` with zero 33 MB blit.
- Leak Tracing (`LeakTracing` / alias `LtEVSM`) — modernized OpenGL 4.5 + OptiX 9.1 implementation of Kern, Brüll, & Grosch (EGSR 2024): (1) renders an unbiased `2048×2048` `GL_DEPTH_COMPONENT32F` shadow map (zero depth bias / polygon offset), (2) evaluates on-the-fly `2×2` `textureGather` receiver-shifted EVSM (`c_pos=20`, `c_neg=5`, `minVar=1e-10`) in a camera depth pre-passed `early_fragment_tests` forward pass with a packed `GL_R32UI` 3-bit temporal Leak Tracing mask (`LTT`, `ST`, `RS`, valid bit + 28-bit window depth), applying 4-frame cyclic `2×2` gather Ray Expansion (`ER`) and static-frame Ray Removal (`RR`) before warp-compacting shadow rays, (3) launches the shared compacted 1D shadow-only OptiX kernel, and (4) resolves lit pixels via indirect `GL_POINTS` while clearing the `RS` bit in `leakMaskCurr` with `imageAtomicAnd`.

#### Stencil Shadow Volumes (`ShadowVolumesRenderer`, GPU Geometry Shader)

- Stencil Shadow Volumes (`HardShadow` / alias `ShadowVolumes`) — accurate binary hard shadows using position-welded 1-to-1 half-edge adjacency (`GL_TRIANGLES_ADJACENCY`) with silhouette/boundary-only GPU geometry-shader extrusion (Stich et al. 2007; Aldridge & Woods 2004), a conservative shallow-BVH light-to-near-plane pyramid test for dynamic Z-Pass (capless) vs. Z-Fail (Carmack's Reverse) selection (Heidmann 1991; Everitt & Kilgard 2002; Lengyel 2002/2005), a depth-only pre-pass into an offscreen `GL_DEPTH24_STENCIL8` FBO, and single-pass forward Phong shading via `GL_STENCIL_INDEX` (`usampler2D`) stencil sampling.
- CC Shadow Volumes (`CCShadowVolumes` / alias `CCSV`) — modernized Lloyd et al. (2004) Culling & Clamping shadow volumes using spatial k-D/BVH triangle clusters, GPU light-view Hi-Z occlusion culling (PSC), camera-depth-guided light-space receiver-bounds culling and continuous shadow-volume clamping, watertight inter-cluster edge stitching, and compute-shader extrusion with indirect stencil rendering (`glDispatchComputeIndirect` + `glDrawArraysIndirect`).
- Per-Triangle Hierarchical Shadow Volumes (`PerTriangleHSV` / alias `PTHSV`) — 100% GPU-driven OpenGL 4.5 compute implementation of Sintorn, Olsson, & Assarsson (SIGGRAPH Asia 2011) and Sintorn, Kämpe, Olsson, & Assarsson (I3D 2014): performs dual `2048×2048` light-depth pre-classification (with `GL_NV_conservative_raster` min-depth and per-pixel 4-tap bilinear slope tests) to resolve coherent lit/shadowed interiors, builds an `8×8`-tile 3D view-sample cluster hierarchy with `log(camZ)` depth-discontinuity splitting (`L0`–`L3` + `Root`) and a `256×256` boundary-receiver Hi-Z pyramid over active boundary pixels only, culls 64-triangle spatial BVH clusters and prepares shadow volumes against light and boundary-receiver Hi-Z (with closed-mesh light back-face culling), tests per-triangle 4-plane shadow volumes top-down via indirect compute dispatches, resolves boundary tiles in shared memory with exact Möller–Trumbore ray evaluation and ray-bias parity against OptiX, and shades directly from the G-Buffer without stencil extraction or manifold requirements.
- ZP+ Stencil Shadow Volumes (`ZPPlus` / alias `ZPass`) — modernized Hornus, Hoberock, Lefebvre, & Hart (I3D 2005) always-Z-Pass shadow volumes: replaces the paper's proposed one-sided clamp extension natively using `GL_DEPTH_CLAMP` + `GL_CLIP_DISTANCE0/1` for the sheared light-to-near-plane frustum cap, uses GPU cluster frustum culling (`glMultiDrawElementsIndirect`) for the near-cap, performs GPU compute-shader silhouette/boundary extrusion with crack-free Case (A)–(D) near-plane handling and Z-Fail fallback when the light is nearly coplanar with the camera near plane, and compacts output triangles for `glDrawArraysIndirect`.

#### Hard Shadow Mapping — Binary (`HardShadowRenderer`, OpenGL 4.5)

- Traditional Shadow Mapping (`TraditionalSM`)
- Shadow Silhouette Maps (`ShadowSilhouetteMaps` / alias `SSM`) — modernized Sen et al. (2003) dual-grid piecewise-linear silhouette reconstruction using GPU `GL_TRIANGLES_ADJACENCY` silhouette extraction, conservative screen-space quad rasterization with 4-connected diagonal clipping, `GL_RG16` closest-visible silhouette storage, clamped receiver-plane depth-slope offset, and `textureGather` + 8-pie-slice shading.
- Alias-Free Shadow Maps (`AliasFreeShadowMaps` / alias `AFSM`) — modernized Aila & Laine (2004) exact per-pixel hard shadows implemented as a 100% GPU-driven OpenGL 4.5 frustum-traced Irregular Z-Buffer (Johnson et al. 2004/2005; Sintorn et al. 2008; Wyman et al. 2015): tight GPU-reduced light-space frustum bounds, 3-level Blelloch prefix-sum sample compaction into a flat per-cell SSBO, per-cell `maxZ` hardware Early-Z depth buffer, compute-clipped/culled triangle preparation with pre-normalized edge planes, conservative rasterization (`GL_NV_conservative_raster` with portable geometry-shader dilation/AABB fallback), and exact 3D frustum-traced triangle-sample intersection writing to a visibility bitmask.
- Reconstructable Geometry Shadow Maps (`RGSM` / alias `ReconstructableGSM`) — modernized OpenGL 4.5 Visibility-Buffer implementation of Dai, Yang, & Feng (I3D 2008) and Du, Feng, Yang, & Shen (JCAD 2016): GPU-fitted asymmetric perspective light frustum over visible camera receivers, `2048×2048` `GL_R32UI` 1-based `gl_PrimitiveID` buffer (zero light-pass geometry shader, 9×–36× less shadow-map memory than fat vertex MRTs), static SSBO geometry + position-welded 1-ring triangle adjacency, fast `2×2` interior single-triangle check, and analytical object-space Möller–Trumbore ray-triangle reconstruction over deduplicated `3×3` neighborhood + 1-ring adjacent triangles.
- Sub-Pixel Shadow Mapping (`SPSM` / alias `SubPixelSM`) — modernized OpenGL 4.5 dual Visibility-Buffer implementation of Lecocq, Gautron, Marvie, & Sourimant (Technicolor): GPU-fitted asymmetric perspective light frustum, 2-layer conservative depth-peeled `2048×2048` `GL_R32UI` 1-based `gl_PrimitiveID` buffers (`GL_NV_conservative_raster` with geometry-shader dilation/AABB fallback and Early-Z-preserving `layout(depth_greater)` lower-bound clamping), ultra-lean zero-array fullscreen resolve with `textureGather` `2×2` coherent fast paths, indirect boundary-only `glDrawArraysIndirect(GL_POINTS)` pass for deduplicated `3×3` exact object-space Möller–Trumbore ray-triangle tests and analytical light-space shadow-edge reconstruction (isolated-neighbor discard, Sobel tangent, bisector-filtered vertex projection, edge-occlusion discard, anti-occluder-fusion guards, and coherent `2×2` bilinear depth fallback).
- Shadow Map Silhouette Revectorization (`ConservativeSMSR`, `NonConservativeSMSR`)

#### Filtered Hard Shadows — Non-Binary (`HardShadowRenderer`, OpenGL 4.5)

- Bilinear & Tricubic Percentage-Closer Filtering (`BilinearPCF`, `TricubicPCF`)
- Variance Shadow Mapping (`VSM`)
- Exponential Shadow Mapping (`ESM`)
- Exponential Variance Shadow Mapping (`EVSM`)
- Moment Shadow Mapping (`MSM`)
- Revectorization-Based Shadow Mapping (`RSMSS`, `RPCFPlusSMSR`, `RPCFPlusRSMSS`)
- Euclidean Distance Transform Shadow Mapping (`EDTSM`, OpenGL Compute Shader PBA2D)

#### Soft Shadow Mapping (`SoftShadowRenderer`, OpenGL 4.5)

- Percentage-Closer Soft Shadows (`PCSS`)
- Summed-Area Variance Shadow Mapping (`SAVSM`)
- Variance Soft Shadow Mapping (`VSSM`)
- Exponential Soft Shadow Mapping (`ESSM`)
- Moment Soft Shadow Mapping (`MSSM`)
- Revectorization-Based Soft Shadow Mapping (`RBSSM`)
- Euclidean Distance Transform Soft Shadow Mapping (`EDTSSM`, OpenGL Compute Shader PBA2D)
- Screen-Space Percentage-Closer Soft Shadows (`SSPCSS`)
- Screen Space Anisotropic Blurred Soft Shadows (`SSABSS`)
- Separable Soft Shadow Mapping (`SSSM`)
- Screen-Space Revectorization-Based Soft Shadow Mapping (`SSRBSSM`)
- Screen-Space Euclidean Distance Transform Soft Shadow Mapping (`SSEDTSSM`, OpenGL Compute Shader PBA2D)
- Monte Carlo and Adaptive Light Source Sampling (`MonteCarlo`, `AdaptiveSampling`, `RBAdaptiveSampling`)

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

- **C++23 compiler** (Visual Studio 2022 17.10+ / MSVC, GCC 14+, or Clang 18+)
- **CMake** 3.20 or newer
- **OpenGL 4.5+ Core Profile** capable GPU and driver (GLU is not required; CUDA/OptiX is optional for the `RayTracing` hard shadow reference)
- **GLEW**
- **FreeGLUT** (or GLUT)
- **GLM**
- **stb** (`stb_image.h`, `stb_image_write.h`)
- **tinyobjloader**

All 33 OpenGL shadow techniques (including `EDTSM`, `EDTSSM`, and `SSEDTSSM` via OpenGL 4.5 Compute Shader PBA2D) build and run on any OpenGL 4.5+ Core Profile GPU without CUDA. When the NVIDIA CUDA Toolkit is installed, CMake automatically enables the optional `RayTracing`, `HybridRayTracing`, and `LeakTracing` (OptiX 9.1) techniques (fetching `NVIDIA/optix-dev` headers if not found locally, or overriding via `-DOPTIX_INCLUDE_DIR=<path>`).

## Installing Dependencies

### Windows (Recommended: Visual Studio 2022 + vcpkg)

The repository includes a [vcpkg.json](vcpkg.json) manifest listing `freeglut`, `glew`, `glm`, `stb`, and `tinyobjloader`.

1. Install **Visual Studio 2022** with the **Desktop development with C++** workload (includes MSVC, CMake, and vcpkg).
2. When configuring CMake (below), pass the vcpkg toolchain file — either Visual Studio 2022's built-in vcpkg or your own `VCPKG_ROOT` installation. vcpkg will automatically download and build the dependencies.

> **Manual Windows setup (without vcpkg):** Install GLEW, FreeGLUT, GLM, stb, and tinyobjloader manually and pass `-DCMAKE_PREFIX_PATH=<paths>` to CMake.

### Linux (Ubuntu / Debian)

```bash
sudo apt update
sudo apt install build-essential cmake libgl1-mesa-dev \
    libglew-dev freeglut3-dev libglm-dev libstb-dev libtinyobjloader-dev
```

### macOS

Note: macOS OpenGL is capped at 4.1, which does not support OpenGL 4.5 Core Profile / Compute Shaders required by this build.

## Building with CMake

### Windows (Visual Studio 2022 + built-in vcpkg)

Open **Developer PowerShell for VS 2022** (or PowerShell with `cmake` in `PATH`) from the repository root:

```powershell
$vcpkgToolchain = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\vcpkg\scripts\buildsystems\vcpkg.cmake"
cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE="$vcpkgToolchain"
cmake --build build --config Release
```

*(If you use a standalone vcpkg clone, replace `$vcpkgToolchain` with `"$env:VCPKG_ROOT\scripts\buildsystems\vcpkg.cmake"`.)*

The executable is written to `build\Release\RealTimeShadows.exe`.

### Linux / macOS

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The executable is written to `build/RealTimeShadows`.

### CMake Options

| Option | Default | Description |
| --- | --- | --- |
| `-DRTS_ENABLE_CLANG_TIDY=ON\|OFF` | `OFF` | Enable `clang-tidy` static analysis during C++ builds |
| `-DRTS_ENABLE_OPTIX=ON\|OFF` | `ON` | Enable optional NVIDIA OptiX ray-traced hard shadow reference (requires CUDA Toolkit) |

## Formatting & Static Analysis

- **`clang-format`** (`.clang-format` / `.clang-format-ignore`) handles code formatting and style checks (excluding `include/glm/` and `RBSMinUnity/`):
  ```powershell
  cmake --build build --config Release --target format        # Auto-format C++/CUDA sources
  cmake --build build --config Release --target format-check  # Check formatting (CI-friendly)
  ```
- **`clang-tidy`** (`.clang-tidy`) runs static analysis on C++ targets:
  - Configure with `-DRTS_ENABLE_CLANG_TIDY=ON` to run during builds, or run on demand via MSBuild / `clang-tidy -p build`.

## Running the Application

`RealTimeShadows` takes a scene configuration file as its first command-line argument and optional flags:

- `--output <image_path>` — Render frames, save the final frame to an image file (e.g., PNG), print `PERF:` timing metrics, and exit automatically.
- `--technique <name>` — Select a specific shadow technique at startup (case-insensitive; e.g., `TraditionalSM`, `ConservativeSMSR`, `PCSS`, `SSABSS`, `RBAdaptiveSampling`).
- `--frames <N>` — Number of timed frames (after 1 warmup frame) to measure before capturing `--output` (default: `5`).
- `--width <W>` / `--height <H>` — Override the render resolution in pixels (e.g., `--width 1920 --height 1080`).
- `--offscreen` — Render into a hidden offscreen framebuffer object (FBO) instead of displaying a window (requires `--output`). Avoids desktop window clamping and VSync waits.

**Run from the repository root** so relative paths inside `Configs/*.txt` (like `OBJ/Armadillo/armadillo.obj`) and `Shaders/` resolve correctly. Shaders are automatically resolved from `./Shaders/` or the source directory fallback (`RTS_SHADER_BASE_DIR`).

### Examples (from the repository root)

**Windows (PowerShell):**

```powershell
.\build\Release\RealTimeShadows.exe Configs/Armadillo.txt
.\build\Release\RealTimeShadows.exe Configs/Armadillo.txt --technique HardShadow
.\build\Release\RealTimeShadows.exe Configs/Armadillo.txt --technique PCSS
```

**Linux / macOS:**

```bash
./build/RealTimeShadows Configs/Armadillo.txt
./build/RealTimeShadows Configs/Armadillo.txt --technique HardShadow
./build/RealTimeShadows Configs/Armadillo.txt --technique PCSS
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

The repository includes **1,596 CTest runtime rendering tests** (`tests/ValidateRenderTest.cpp`, or 1,470 without CUDA/OptiX) covering 38 tested techniques across **all 14 scenes** in `Configs/` and **3 resolutions** (`1280x720` HD, `1920x1080` Full HD, `3840x2160` 4K). (`ConservativeSMSR` remains available interactively in the application as a baseline but is excluded from CTest and `report.html`.) Each test runs offscreen and writes images to `build/test_outputs/<scene>/<WxH>/`. When OptiX is enabled, `<Scene>_<WxH>_RayTracing_HardShadow` runs first per `(scene, resolution)` pair as a fixture and the binary hard shadow techniques (`HybridRayTracing_HardShadow`, `LeakTracing_HardShadow`, `ShadowVolumes_HardShadow`, `ShadowVolumes_CCShadowVolumes`, `ShadowVolumes_PerTriangleHSV`, `ShadowVolumes_ZPPlus`, `TraditionalSM`, `ShadowSilhouetteMaps`, `AliasFreeShadowMaps`, `RGSM`, `SPSM`, `NonConservativeSMSR`) report and validate objective PSNR, SSIM, RMSE, and diff-pixel metrics against `ray_tracing_hard.png`, emitting 4× amplified error heatmaps (`diff_*.png`). Non-binary **Filtered Hard Shadows** (`BilinearPCF`, `TricubicPCF`, `VSM`, `ESM`, `EVSM`, `MSM`, `RSMSS`, `RPCFPlusSMSR`, `RPCFPlusRSMSS`, `EDTSM`) and **Soft Shadows** are not compared against ray tracing. Every test run updates an interactive offline HTML dashboard at `build/test_outputs/report.html` with resolution tabs, all-scene tabs, dynamic category/status/search filtering across KPI cards, **Quality vs Performance** Pareto chart, **Shadow Frame Time** bar chart (with Auto/Linear/Log scale toggle including Soft Shadows), **PSNR & Error Rate** chart, **Resolution Scaling** comparison chart, sortable tables, and an interactive split-slider/side-by-side modal (regenerable via `cmake --build build --config Release --target test-report` or `ValidateRenderTest --generate-report build/test_outputs/performance_metrics.csv build/test_outputs/report.html`). Override scenes via `-DRTS_TEST_SCENES="Configs/Door.txt;Configs/YeahRight.txt"` or `-DRTS_TEST_SCENE=Configs/Door.txt`, and resolutions via `-DRTS_TEST_RESOLUTIONS="1280x720;1920x1080;3840x2160"` or `-DRTS_TEST_RESOLUTION=1920x1080`. Whenever a technique is modified, run all tests for that technique across all scenes and resolutions using its exact CTest label (`-L "^<Technique>$"`). Tests require an OpenGL display/GPU context (on headless Linux, wrap `ctest` with `xvfb-run -a`).

```powershell
# Windows (PowerShell)
ctest --test-dir build -C Release -L "^PCSS$" --output-on-failure --verbose
ctest --test-dir build -C Release -L "^FullHD$" --output-on-failure
ctest --test-dir build -C Release --output-on-failure
```

```bash
# Linux / macOS
ctest --test-dir build -L "^PCSS$" --output-on-failure --verbose
ctest --test-dir build -L "^ScreenSpaceSoftShadow$" --output-on-failure
ctest --test-dir build --output-on-failure
```

Use `-DRTS_TEST_SCENE=<config>` / `-DRTS_TEST_RESOLUTION=<WxH>` to narrow the suite, or `-DBUILD_TESTING=OFF` to disable tests.

## Controls

- **Right-click**: Open the context menu to switch shadow techniques, enable/disable scene/light/camera transformations, toggle light animation, adjust parameters, or print scene coordinates to the console.
- **Arrow keys / Page Up / Page Down**: Move or rotate the selected target (scene, camera, or light), or adjust shadow parameters when toggled on in the menu.
- **`Esc`**: Exit the application.
- **Additional keys:**
  - `s`: Toggle Summed-Area Table (SAT) mode (soft shadow mapping)
  - `k`: Print current kernel size (Gaussian order for hard shadows, kernel size for soft shadows)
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
- P. Sen, M. Cammarano, and P. Hanrahan. *Shadow Silhouette Maps.* ACM Transactions on Graphics (SIGGRAPH), 2003. (SSM)
- T. Aila and S. Laine. *Alias-Free Shadow Maps.* Proceedings of the Eurographics Symposium on Rendering (EGSR), 2004. (AFSM)
- T. Aila and T. Akenine-Möller. *A Hierarchical Shadow Volume Algorithm.* Proceedings of ACM SIGGRAPH / Eurographics Workshop on Graphics Hardware, 2004. (Hierarchical shadow volumes)
- G. S. Johnson, W. R. Mark, and C. A. Burns. *The Irregular Z-Buffer and its Application to Shadow Mapping.* Technical Report TR-04-09, University of Texas at Austin, 2004; and G. S. Johnson, J. Lee, C. A. Burns, and W. R. Mark. *The Irregular Z-Buffer: Hardware Acceleration for Irregular Data Structures.* ACM Transactions on Graphics, 24(4), 2005. (IZB)
- J. Hasselgren, T. Akenine-Möller, and L. Ohlsson. *Conservative Rasterization.* In *GPU Gems 2*, Chapter 42, Addison-Wesley, 2005. (Software conservative rasterization fallback)
- R. Fernando. *Percentage-Closer Soft Shadows.* 2005. (PCSS)
- T. Pham and L. van Vliet. *Separable Bilateral Filtering for Fast Video Preprocessing.* 2005. (Separable Bilateral Filter)
- J. Hensley et al. *Fast Summed-Area Table Generation and Its Applications.* 2005. (Summed-Area Tables on GPU)
- C. Sigg and M. Hadwiger. *Fast Third-Order Texture Filtering.* 2006. (Bicubic filtering)
- W. Donnelly and A. Lauritzen. *Variance Shadow Maps.* 2006. (VSM)
- G. Guennebaud et al. *Real-Time Soft Shadow Mapping by Backprojection.* 2006. (Hierarchical Shadow Map)
- A. Lauritzen. *Summed-Area Variance Shadow Maps.* 2007. (SAVSM; bias and light-bleeding reduction in VSM)
- T. Annen et al. *Exponential Shadow Maps.* 2008. (ESM)
- Q. Dai, B. Yang, and J. Feng. *Reconstructable Geometry Shadow Maps.* Proceedings of ACM SIGGRAPH Symposium on Interactive 3D Graphics and Games (I3D), 2008. (RGSM)
- A. Lauritzen and M. McCool. *Layered Variance Shadow Maps.* 2008. (EVSM)
- E. Sintorn, E. Eisemann, and U. Assarsson. *Sample-Based Visibility for Soft Shadows using Alias-Free Shadow Maps.* Computer Graphics Forum (EGSR), 27(4), 2008. (GPU irregular shadow map rasterization)
- E. Sintorn, O. Olsson, and U. Assarsson. *An Efficient Alias-Free Shadow Algorithm for Opaque and Transparent Objects using Per-Triangle Shadow Volumes.* ACM Transactions on Graphics (SIGGRAPH Asia), 30(6), 2011. (Per-triangle hierarchical shadow volumes)
- E. Sintorn, V. Kämpe, O. Olsson, and U. Assarsson. *Per-Triangle Shadow Volumes Using a View-Sample Cluster Hierarchy.* Proceedings of ACM SIGGRAPH Symposium on Interactive 3D Graphics and Games (I3D), 2014. (View-sample cluster hierarchy for per-triangle shadow volumes)
- F. Zhang et al. *Practical Cascaded Shadow Maps.* 2009. (Temporal aliasing stabilization for fitting)
- M. MohammadBagher et al. *Screen-Space Percentage-Closer Soft Shadows.* 2010. (SSPCSS; screen-space filter size)
- B. Yang et al. *Variance Soft Shadow Mapping.* 2010. (VSSM)
- T. Cao et al. *Parallel Banding Algorithm to Compute Exact Distance Transform with the GPU.* 2010. (PBA2D / Euclidean Distance Transform)
- E. Eisemann et al. *Real-Time Shadows.* 2011. (Reference book)
- Z. Zheng and S. Saito. *Screen Space Anisotropic Blurred Soft Shadows.* 2011. (SSABSS)
- M. Schwärzler et al. *Fast Accurate Soft Shadows with Adaptive Light Source Sampling.* 2012. (Adaptive Light Source Sampling)
- L. Shen et al. *Exponential Soft Shadow Mapping.* 2013. (ESSM)
- P. Lecocq, P. Gautron, J.-E. Marvie, and G. Sourimant. *Sub-Pixel Shadow Mapping.* ACM SIGGRAPH Talks (2013) / I3D (2014). (SPSM)
- V. Boundarev. *Shadow Map Silhouette Revectorization.* 2014. (SMSR)
- C. Peters and R. Klein. *Moment Shadow Mapping.* 2015. (MSM)
- J. M. Buades et al. *Separable Soft Shadow Mapping.* 2015. (SSSM)
- C. Wyman, R. Hoetzlein, and A. Lefohn. *Frustum-Traced Raster Shadows: Revisiting Irregular Z-Buffers.* Proceedings of ACM SIGGRAPH Symposium on Interactive 3D Graphics and Games (I3D), 2015. (Modern GPU frustum-traced IZB)
- C. Peters et al. *Beyond Hard Shadows: Moment Shadow Maps for Single Scattering, Soft Shadows and Translucent Occluders.* 2016. (MSSM)
- W. Du, J. Feng, B. Yang, and L. Shen. *Geometric Shadow Mapping via Triangle-Based Reconstruction.* Journal of Computer-Aided Design & Computer Graphics, 2016. (GSM)
- M. Macedo and A. Apolinário. *Revectorization-Based Shadow Mapping.* 2016. (RBSM)
- M. Macedo and A. Apolinário. *Revectorization-based Accurate Soft Shadow using Adaptive Area Light Source Sampling.* 2017. (RBSSM)
- M. Macedo and A. Apolinário. *Euclidean Distance Transform Shadow Mapping.* 2017. (EDTSM)
- M. Macedo and A. Apolinário. *Euclidean Distance Transform Soft Shadow Mapping.* 2017. (EDTSSM)
- M. Macedo, A. Teixeira, A. Apolinário, and K. Agüero. *Hard Shadow Anti-Aliasing for Spot Lights in a Game Engine.* SBGAMES 2017.

### Optimization, Ray Tracing & Evaluation Papers

- M. Segal, C. Korobkin, R. van Widenfelt, J. Foran, and P. Haeberli. *Fast Shadows and Lighting Effects Using Texture Mapping.* SIGGRAPH 1992. (Projective shadow mapping and hardware depth comparison / `sampler2DShadow`)
- S. Morein. *ATI Radeon HyperZ Technology.* Hot3D / Graphics Hardware, 2000. (Early-Z / Hierarchical-Z rejection and double-rate depth-only rasterization)
- C. Everitt and M. J. Kilgard. *Practical and Robust Stenciled Shadow Volumes for Hardware-Accelerated Rendering.* NVIDIA Technical Report / GDC, 2002. (Z-Fail / Carmack's Reverse infinite shadow volumes and depth clamping)
- E. Lengyel. *The Mechanics of Robust Stencil Shadows.* Gamasutra, 2002; and *Hybrid Shadow Volumes.* In *Mathematics for 3D Game Programming and Computer Graphics*, 2005. (Convex light-to-near-plane pyramid test for dynamic Z-Pass vs. Z-Fail shadow volume selection)
- G. Aldridge and E. Woods. *Robust, Geometry-Independent Shadow Volumes.* Proceedings of GRAPHITE, 2004. (Non-manifold / open-mesh silhouette determination and boundary-edge shadow volume extrusion)
- D. B. Lloyd, J. Wendt, N. K. Govindaraju, and D. Manocha. *CC Shadow Volumes.* Proceedings of the Eurographics Symposium on Rendering (EGSR), 2004. (Shadow volume culling and clamping)
- S. Hornus, J. Hoberock, S. Lefebvre, and J. C. Hart. *ZP+: Correct Z-pass Stencil Shadows.* Proceedings of ACM SIGGRAPH Symposium on Interactive 3D Graphics and Games (I3D), 2005. (Near-plane-capped Z-Pass stencil shadow volumes)
- S. Hargreaves and M. Harris. *Deferred Shading.* Game Developers Conference (GDC), 2004. (G-buffer memory bandwidth trade-offs and forward vs. deferred pipelines)
- Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE Transactions on Image Processing, 2004. (SSIM reference quality metric)
- D. Shishkovtsov. *Deferred Shading in S.T.A.L.K.E.R.* GPU Gems 2, 2005. (Compact G-buffer attribute packing)
- M. Mittring. *Finding Next Gen: CryEngine 2.* SIGGRAPH Courses, 2007. (Depth pre-pass / Z-prepass for overdraw elimination in forward rendering)
- M. Stich, C. Wächter, and A. Keller. *Efficient and Robust Shadow Volumes Using Hierarchical Occlusion Culling and Geometry Shaders.* GPU Gems 3, 2007. (`GL_TRIANGLES_ADJACENCY` silhouette-edge GPU geometry-shader extrusion and adaptive Z-Pass/Z-Fail selection)
- S. G. Parker, J. Bigler, A. Dietrich, H. Friedrich, J. Hoberock, D. Luebke, D. McAllister, M. McGuire, K. Morley, A. Robison, and M. Stich. *OptiX: A General Purpose Ray Tracing Engine.* ACM Transactions on Graphics (SIGGRAPH), 2010. (NVIDIA OptiX ray-tracing pipeline)
- T. Harada, J. McKee, and J. C. Yang. *Forward+: Bringing Deferred Lighting to the Next Level.* Eurographics Short Papers, 2012. (Depth pre-pass + forward shading to eliminate heavy G-buffer bandwidth)
- E. Chan and F. Durand. *An Efficient Hybrid Shadow Rendering Algorithm.* Proceedings of the Eurographics Symposium on Rendering (EGSR), 2004. (Shadow-map discontinuity classification for selective exact hard shadows)
- J. Isidoro. *Shadow Mapping: GPU-based Tips and Techniques.* Game Developers Conference (GDC), 2006. (Receiver-plane depth-slope bias)
- S. Hertel, K. Hormann, and R. Westermann. *A Hybrid GPU Rendering Pipeline for Alias-Free Hard Shadows.* Eurographics / *Computer Graphics Forum*, 2009. (Shadow-map-guided edge-only hybrid ray-traced hard shadows)
- C. Barré-Brisebois, H. Halén, G. Wihlidal, A. Lauritzen, J. Bekkers, T. Stachowiak, and J. Andersson. *Hybrid Rendering for Real-Time Ray Tracing.* In *Ray Tracing Gems*, Chapter 25, Apress, 2019. (Hybrid rasterization + RT shadow/secondary-ray architecture)
- J. Bokšanský, M. Wimmer, and J. Bittner. *Ray Traced Shadows: Maintaining Real-Time Frame Rates.* In *Ray Tracing Gems*, Chapter 13, Apress, 2019. (Real-time ray-traced shadows and performance strategies)
- J. Burgess. *RTX On—The NVIDIA Turing GPU.* IEEE Micro, 2020. (Hardware RT-core BVH traversal and triangle intersection)
- NVIDIA Corporation. *Shader Execution Reordering.* NVIDIA Whitepaper, 2022. (Dynamic thread reordering via `optixReorder` to reduce ray-tracing divergence)
- R. Kern, F. Brüll, and T. Grosch. *Real-Time Pixel-Perfect Hard Shadows with Leak Tracing.* Proceedings of the Eurographics Symposium on Rendering (EGSR), 2024. (On-the-fly EVSM leak tracing test and 3-bit temporal mask)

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
