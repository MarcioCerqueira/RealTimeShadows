#include "RayTracingRenderer.h"
#include "AppUtils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>
#include <GL/glew.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/type_ptr.hpp>

#ifdef RTS_ENABLE_OPTIX

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#endif

#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>
#include "RayTracingParams.h"

namespace {

constexpr size_t kMaxSceneTextures = 3uz;

void checkCuda(cudaError_t result, std::string_view expr) {
    if (result != cudaSuccess) {
        throw std::runtime_error(
            std::format("CUDA error in {}: {} ({})", expr, cudaGetErrorString(result), static_cast<int>(result)));
    }
}

void checkOptix(OptixResult result, std::string_view expr, std::string_view log = {}) {
    if (result != OPTIX_SUCCESS) {
        if (!log.empty()) {
            throw std::runtime_error(std::format("OptiX error in {}: {} ({})\nLog: {}", expr, optixGetErrorName(result),
                                                 optixGetErrorString(result), log));
        }
        throw std::runtime_error(
            std::format("OptiX error in {}: {} ({})", expr, optixGetErrorName(result), optixGetErrorString(result)));
    }
}

void optixLogCallback(unsigned int level, const char *tag, const char *message, [[maybe_unused]] void *cbdata) {
    if (level <= 2u && tag != nullptr && message != nullptr) {
        std::println(stderr, "[OptiX][{}][{}] {}", level, tag, message);
    }
}

void drainGlErrors() noexcept {
    while (glGetError() != GL_NO_ERROR) {
    }
}

void checkGlError(std::string_view expr) {
    if (const GLenum err = glGetError(); err != GL_NO_ERROR) {
        drainGlErrors();
        throw std::runtime_error(std::format("OpenGL error in {}: 0x{:x}", expr, err));
    }
}

struct DeviceBuffer {
    void *ptr = nullptr;
    size_t sizeBytes = 0uz;

    DeviceBuffer() = default;
    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer &&other) noexcept
        : ptr(std::exchange(other.ptr, nullptr)), sizeBytes(std::exchange(other.sizeBytes, 0uz)) {}
    DeviceBuffer &operator=(DeviceBuffer &&other) noexcept {
        if (this != &other) {
            reset();
            ptr = std::exchange(other.ptr, nullptr);
            sizeBytes = std::exchange(other.sizeBytes, 0uz);
        }
        return *this;
    }

    void allocate(size_t bytes) {
        reset();
        if (bytes == 0uz) {
            return;
        }
        checkCuda(cudaMalloc(&ptr, bytes), "cudaMalloc");
        sizeBytes = bytes;
    }

    void upload(const void *src, size_t bytes) {
        allocate(bytes);
        if (bytes > 0uz && src != nullptr) {
            checkCuda(cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy(HtoD)");
        }
    }

    [[nodiscard]] CUdeviceptr devicePtr() const noexcept { return reinterpret_cast<CUdeviceptr>(ptr); }

    void reset() noexcept {
        if (ptr != nullptr) {
            cudaFree(std::exchange(ptr, nullptr));
            sizeBytes = 0uz;
        }
    }
};

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) EmptySbtRecord {
    std::array<char, OPTIX_SBT_RECORD_HEADER_SIZE> header{};
};

std::filesystem::path resolveOptixIrPath() {
    const std::filesystem::path fileName = "HardShadow.optixir";
#ifdef RTS_OPTIX_IR_DIR
    std::filesystem::path configured = std::filesystem::path(RTS_OPTIX_IR_DIR) / fileName;
    std::error_code ec;
    if (std::filesystem::is_regular_file(configured, ec) && !ec) {
        return configured;
    }
#endif
    return std::filesystem::path("optixir") / fileName;
}

std::vector<char> readBinaryFile(const std::filesystem::path &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error(std::format("Failed to open OptiX IR file \"{}\"", path.string()));
    }
    const auto fileSize = file.tellg();
    if (fileSize <= 0) {
        throw std::runtime_error(std::format("OptiX IR file \"{}\" is empty", path.string()));
    }
    std::vector<char> data(static_cast<size_t>(fileSize));
    file.seekg(0, std::ios::beg);
    if (!file.read(data.data(), fileSize)) {
        throw std::runtime_error(std::format("Failed to read OptiX IR file \"{}\"", path.string()));
    }
    return data;
}

void unregisterCudaResource(cudaGraphicsResource_t &res) noexcept {
    if (res != nullptr) {
        cudaGraphicsUnregisterResource(std::exchange(res, nullptr));
    }
}

void destroyTexObject(cudaTextureObject_t &tex) noexcept {
    if (tex != 0) {
        cudaDestroyTextureObject(std::exchange(tex, 0));
    }
}

void destroySurfObject(cudaSurfaceObject_t &surf) noexcept {
    if (surf != 0) {
        cudaDestroySurfaceObject(std::exchange(surf, 0));
    }
}

void freeCudaArray(cudaArray_t &arr) noexcept {
    if (arr != nullptr) {
        cudaFreeArray(std::exchange(arr, nullptr));
    }
}

void freeCudaMipmappedArray(cudaMipmappedArray_t &arr) noexcept {
    if (arr != nullptr) {
        cudaFreeMipmappedArray(std::exchange(arr, nullptr));
    }
}

void destroyExternalMemory(cudaExternalMemory_t &mem) noexcept {
    if (mem != nullptr) {
        cudaDestroyExternalMemory(std::exchange(mem, nullptr));
    }
}

void destroyExternalSemaphore(cudaExternalSemaphore_t &sem) noexcept {
    if (sem != nullptr) {
        cudaDestroyExternalSemaphore(std::exchange(sem, nullptr));
    }
}

void deleteGlTexture(GLuint &tex) noexcept {
    if (tex != 0u) {
        glDeleteTextures(1, &tex);
        tex = 0u;
    }
}

void deleteGlFramebuffer(GLuint &fbo) noexcept {
    if (fbo != 0u) {
        glDeleteFramebuffers(1, &fbo);
        fbo = 0u;
    }
}

void deleteGlBuffer(GLuint &buf) noexcept {
    if (buf != 0u) {
        glDeleteBuffers(1, &buf);
        buf = 0u;
    }
}

void deleteGlVertexArray(GLuint &vao) noexcept {
    if (vao != 0u) {
        glDeleteVertexArrays(1, &vao);
        vao = 0u;
    }
}

void deleteGlMemoryObject(GLuint &mem) noexcept {
    if (mem != 0u) {
        if (glDeleteMemoryObjectsEXT != nullptr) {
            glDeleteMemoryObjectsEXT(1, &mem);
        }
        mem = 0u;
    }
}

void deleteGlSemaphore(GLuint &sem) noexcept {
    if (sem != 0u) {
        if (glDeleteSemaphoresEXT != nullptr) {
            glDeleteSemaphoresEXT(1, &sem);
        }
        sem = 0u;
    }
}

#ifdef _WIN32
class UniqueWinHandle {
  public:
    explicit UniqueWinHandle(HANDLE h = nullptr) noexcept : handle(h) {}
    ~UniqueWinHandle() { reset(); }

    UniqueWinHandle(const UniqueWinHandle &) = delete;
    UniqueWinHandle &operator=(const UniqueWinHandle &) = delete;
    UniqueWinHandle(UniqueWinHandle &&other) noexcept : handle(std::exchange(other.handle, nullptr)) {}
    UniqueWinHandle &operator=(UniqueWinHandle &&other) noexcept {
        if (this != &other) {
            reset(std::exchange(other.handle, nullptr));
        }
        return *this;
    }

    void reset(HANDLE newHandle = nullptr) noexcept {
        if (handle != nullptr && handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
        }
        handle = newHandle;
    }

    [[nodiscard]] HANDLE get() const noexcept { return handle; }
    [[nodiscard]] explicit operator bool() const noexcept {
        return handle != nullptr && handle != INVALID_HANDLE_VALUE;
    }

  private:
    HANDLE handle = nullptr;
};

using PFNCreateDXGIFactory1 = HRESULT(WINAPI *)(REFIID, void **);
using PFND3D12CreateDevice = HRESULT(WINAPI *)(IUnknown *, D3D_FEATURE_LEVEL, REFIID, void **);

struct SharedD3D12Texture {
    Microsoft::WRL::ComPtr<ID3D12Resource> d3dResource;
    GLuint glMemObj = 0u;
    GLuint glTex = 0u;
    cudaExternalMemory_t cudaExtMem = nullptr;
    cudaMipmappedArray_t cudaMipArray = nullptr;
    cudaArray_t cudaLevelArray = nullptr;

    void reset() noexcept {
        cudaLevelArray = nullptr;
        freeCudaMipmappedArray(cudaMipArray);
        destroyExternalMemory(cudaExtMem);
        deleteGlTexture(glTex);
        deleteGlMemoryObject(glMemObj);
        d3dResource.Reset();
    }
};

constexpr int kHybridShadowMapSize = 2048;
constexpr size_t kMaxHybridBoundaryRays = 8'388'608uz;

constexpr size_t alignUp(size_t value, size_t alignment) noexcept {
    return (value + alignment - 1uz) & ~(alignment - 1uz);
}

struct HybridBufferLayout {
    std::uint32_t maxBoundaryRays = 0u;
    size_t raysOffset = 0uz;
    size_t raysBytes = 0uz;
    size_t pixelsOffset = 0uz;
    size_t pixelsBytes = 0uz;
    size_t flagsOffset = 0uz;
    size_t flagsBytes = 0uz;
    size_t totalBytes = 0uz;
};

HybridBufferLayout computeHybridLayout(int width, int height) noexcept {
    const size_t pixelCount = static_cast<size_t>(std::max(width, 1)) * static_cast<size_t>(std::max(height, 1));
    HybridBufferLayout l{};
    l.maxBoundaryRays = static_cast<std::uint32_t>(std::min(pixelCount, kMaxHybridBoundaryRays));
    l.raysOffset = alignUp(16uz, 256uz);
    l.raysBytes = static_cast<size_t>(l.maxBoundaryRays) * sizeof(float4);
    l.pixelsOffset = alignUp(l.raysOffset + l.raysBytes, 256uz);
    l.pixelsBytes = static_cast<size_t>(l.maxBoundaryRays) * sizeof(std::uint32_t) * 2uz;
    l.flagsOffset = alignUp(l.pixelsOffset + l.pixelsBytes, 256uz);
    l.flagsBytes = static_cast<size_t>(l.maxBoundaryRays) * sizeof(std::uint32_t);
    l.totalBytes = alignUp(l.flagsOffset + l.flagsBytes, 65'536uz);
    return l;
}

struct SharedD3D12Buffer {
    Microsoft::WRL::ComPtr<ID3D12Resource> d3dResource;
    GLuint glMemObj = 0u;
    GLuint glBuf = 0u;
    cudaExternalMemory_t cudaExtMem = nullptr;
    void *cudaDevPtr = nullptr;

    void reset() noexcept {
        if (cudaDevPtr != nullptr) {
            cudaFree(std::exchange(cudaDevPtr, nullptr));
        }
        destroyExternalMemory(cudaExtMem);
        deleteGlBuffer(glBuf);
        deleteGlMemoryObject(glMemObj);
        d3dResource.Reset();
    }
};

bool hasExternalMemoryAndSemaphoreExtensions() noexcept {
    return GLEW_EXT_memory_object != 0 && GLEW_EXT_memory_object_win32 != 0 && GLEW_EXT_semaphore != 0 &&
           GLEW_EXT_semaphore_win32 != 0 && glCreateMemoryObjectsEXT != nullptr &&
           glImportMemoryWin32HandleEXT != nullptr && glMemoryObjectParameterivEXT != nullptr &&
           glTextureStorageMem2DEXT != nullptr && glNamedBufferStorageMemEXT != nullptr &&
           glDeleteMemoryObjectsEXT != nullptr && glGenSemaphoresEXT != nullptr &&
           glImportSemaphoreWin32HandleEXT != nullptr && glSemaphoreParameterui64vEXT != nullptr &&
           glWaitSemaphoreEXT != nullptr && glSignalSemaphoreEXT != nullptr && glDeleteSemaphoresEXT != nullptr;
}
#endif

} // namespace

struct RayTracingRenderer::Impl {
    bool initialized = false;
    bool interopInitialized = false;
    bool useExternalInterop = false;
    bool externalInteropFailed = false;
    bool writingDirectToOutputFbo = false;
    bool hasHybridResources = false;

    int cudaDevice = 0;
    cudaDeviceProp cudaDevProp{};
    int registeredWidth = 0;
    int registeredHeight = 0;
    GLuint registeredOutputFbo = 0u;
    float rayBias = 1e-4f;
    std::uint32_t useTextureForColoring = 0u;
    std::uint32_t useMeshColor = 0u;
    std::uint32_t numTextures = 0u;

    cudaStream_t stream = nullptr;
    OptixDeviceContext optixContext = nullptr;
    OptixModule optixModule = nullptr;
    OptixProgramGroup raygenPG = nullptr;
    OptixProgramGroup hybridRaygenPG = nullptr;
    OptixProgramGroup missPG = nullptr;
    OptixProgramGroup hitgroupPG = nullptr;
    OptixPipeline pipeline = nullptr;

    DeviceBuffer raygenRecordBuf;
    DeviceBuffer hybridRaygenRecordBuf;
    DeviceBuffer missRecordBuf;
    DeviceBuffer hitgroupRecordBuf;
    OptixShaderBindingTable sbt{};
    OptixShaderBindingTable hybridSbt{};

    DeviceBuffer vertexBuf;
    DeviceBuffer indexBuf;
    unsigned int gasNumVertices = 0u;
    unsigned int gasTriCount = 0u;

    DeviceBuffer gasOutputBuffer;
    DeviceBuffer gasUpdateTempBuf;
    OptixTraversableHandle gasHandle = 0;
    cudaEvent_t gasStartEvent = nullptr;
    cudaEvent_t gasEndEvent = nullptr;
    bool gasUpdateRecorded = false;

    std::array<cudaArray_t, kMaxSceneTextures> sceneTexArrays{};
    std::array<cudaTextureObject_t, kMaxSceneTextures> sceneTexObjects{};

    RayTracingLaunchParams *hostLaunchParams = nullptr;
    DeviceBuffer launchParamsBuf;

    // Shared GL output & shadow-map-guided hybrid RT resources
    GLuint outputTex = 0u;
    GLuint blitFbo = 0u;
    GLuint hybridGlBuf = 0u;
    HybridBufferLayout hybridLayout{};
    Texture2D hybridShadowMapDepth;
    Framebuffer hybridShadowDepthFbo;
    ShaderProgram hybridClassifyShader;
    ShaderProgram hybridResolveShader;
    GLuint hybridResolveVao = 0u;

    // Leak Tracing (LtEVSM + 3-bit temporal mask) resources
    ShaderProgram leakClassifyShader;
    ShaderProgram leakResolveShader;
    std::array<GLuint, 2> leakMaskTex{0u, 0u};
    int leakMaskWidth = 0;
    int leakMaskHeight = 0;
    int leakCurrIdx = 0;
    std::uint32_t leakFrameIndex = 0u;
    bool leakHasPrevFrame = false;
    glm::mat4 leakPrevMVP{1.0f};
    glm::vec3 leakPrevLightWorld{0.0f};
    glm::mat4 leakPrevModel{1.0f};

    // Fallback cudaGraphicsGLRegister* interop resources
    cudaGraphicsResource_t outputImageResource = nullptr;
    cudaGraphicsResource_t hybridBufResource = nullptr;

#ifdef _WIN32
    HMODULE dxgiModule = nullptr;
    HMODULE d3d12Module = nullptr;
    Microsoft::WRL::ComPtr<ID3D12Device> d3d12Device;
    Microsoft::WRL::ComPtr<ID3D12Fence> d3d12Fence;
    GLuint glSem = 0u;
    cudaExternalSemaphore_t cudaExtSem = nullptr;
    std::uint64_t fenceValue = 0u;

    SharedD3D12Texture sharedOutputTex;
    SharedD3D12Buffer sharedHybridBuf;
    cudaSurfaceObject_t outputSurface = 0;
#endif

    void initCudaAndOptix() {
        unsigned int glDevCount = 0u;
        int glDevice = 0;
        const cudaError_t glDevErr = cudaGLGetDevices(&glDevCount, &glDevice, 1u, cudaGLDeviceListAll);
        if (glDevErr == cudaSuccess && glDevCount > 0u) {
            cudaDevice = glDevice;
            checkCuda(cudaSetDevice(cudaDevice), "cudaSetDevice(GL device)");
        } else {
            cudaDevice = 0;
            checkCuda(cudaSetDevice(0), "cudaSetDevice(0)");
        }

        checkCuda(cudaGetDeviceProperties(&cudaDevProp, cudaDevice), "cudaGetDeviceProperties");

        // Force CUDA runtime context creation on the selected GPU before OptiX init.
        checkCuda(cudaFree(nullptr), "cudaFree(nullptr)");
        checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");
        checkCuda(cudaEventCreate(&gasStartEvent), "cudaEventCreate(gasStart)");
        checkCuda(cudaEventCreate(&gasEndEvent), "cudaEventCreate(gasEnd)");

        checkOptix(optixInit(), "optixInit");

        OptixDeviceContextOptions ctxOptions{};
        ctxOptions.logCallbackFunction = &optixLogCallback;
        ctxOptions.logCallbackLevel = 2;
        checkOptix(optixDeviceContextCreate(nullptr, &ctxOptions, &optixContext), "optixDeviceContextCreate");

        // OptiX SER (optixReorder) was benchmarked on Blackwell (RTX 5050 Laptop) and omitted for uniform
        // single-shader hard shadows because hardware thread reordering added net overhead without shader divergence.

#ifdef RTS_OPTIX_CACHE_DIR
        std::error_code ec;
        std::filesystem::create_directories(RTS_OPTIX_CACHE_DIR, ec);
        if (ec || optixDeviceContextSetCacheLocation(optixContext, RTS_OPTIX_CACHE_DIR) != OPTIX_SUCCESS) {
            optixDeviceContextSetCacheEnabled(optixContext, 0);
        }
#endif

        checkCuda(cudaMallocHost(reinterpret_cast<void **>(&hostLaunchParams), sizeof(RayTracingLaunchParams)),
                  "cudaMallocHost(launchParams)");
        *hostLaunchParams = RayTracingLaunchParams{};
    }

    void buildPipeline() {
        const std::filesystem::path optixIrPath = resolveOptixIrPath();
        const std::vector<char> irData = readBinaryFile(optixIrPath);

        OptixModuleCompileOptions moduleOptions{};
        moduleOptions.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
        moduleOptions.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
        moduleOptions.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

        OptixPipelineCompileOptions pipelineCompileOptions{};
        pipelineCompileOptions.usesMotionBlur = 0;
        pipelineCompileOptions.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipelineCompileOptions.numPayloadValues = 0;
        pipelineCompileOptions.numAttributeValues = 2;
        pipelineCompileOptions.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        pipelineCompileOptions.pipelineLaunchParamsVariableName = "params";
        pipelineCompileOptions.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

        std::string log(4'096uz, '\0');
        size_t logSize = log.size();
        checkOptix(optixModuleCreate(optixContext, &moduleOptions, &pipelineCompileOptions, irData.data(),
                                     irData.size(), log.data(), &logSize, &optixModule),
                   "optixModuleCreate", log.c_str());

        const OptixProgramGroupOptions pgOptions{};

        OptixProgramGroupDesc raygenDesc{};
        raygenDesc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        raygenDesc.raygen.module = optixModule;
        raygenDesc.raygen.entryFunctionName = "__raygen__hard_shadow";

        logSize = log.size();
        checkOptix(optixProgramGroupCreate(optixContext, &raygenDesc, 1u, &pgOptions, log.data(), &logSize, &raygenPG),
                   "optixProgramGroupCreate(raygen)", log.c_str());

        OptixProgramGroupDesc hybridRaygenDesc{};
        hybridRaygenDesc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        hybridRaygenDesc.raygen.module = optixModule;
        hybridRaygenDesc.raygen.entryFunctionName = "__raygen__hybrid_shadow";

        logSize = log.size();
        checkOptix(optixProgramGroupCreate(optixContext, &hybridRaygenDesc, 1u, &pgOptions, log.data(), &logSize,
                                           &hybridRaygenPG),
                   "optixProgramGroupCreate(hybrid raygen)", log.c_str());

        OptixProgramGroupDesc missDesc{};
        missDesc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;

        logSize = log.size();
        checkOptix(optixProgramGroupCreate(optixContext, &missDesc, 1u, &pgOptions, log.data(), &logSize, &missPG),
                   "optixProgramGroupCreate(miss)", log.c_str());

        OptixProgramGroupDesc hitgroupDesc{};
        hitgroupDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;

        logSize = log.size();
        checkOptix(
            optixProgramGroupCreate(optixContext, &hitgroupDesc, 1u, &pgOptions, log.data(), &logSize, &hitgroupPG),
            "optixProgramGroupCreate(hitgroup)", log.c_str());

        const std::array<OptixProgramGroup, 4> programGroups{raygenPG, hybridRaygenPG, missPG, hitgroupPG};

        OptixPipelineLinkOptions linkOptions{};
        linkOptions.maxTraceDepth = 1u;

        logSize = log.size();
        checkOptix(optixPipelineCreate(optixContext, &pipelineCompileOptions, &linkOptions, programGroups.data(),
                                       static_cast<unsigned int>(programGroups.size()), log.data(), &logSize,
                                       &pipeline),
                   "optixPipelineCreate", log.c_str());

        OptixStackSizes stackSizes{};
        for (OptixProgramGroup pg : programGroups) {
            checkOptix(optixUtilAccumulateStackSizes(pg, &stackSizes, pipeline), "optixUtilAccumulateStackSizes");
        }

        unsigned int directCallableTraversal = 0u;
        unsigned int directCallableState = 0u;
        unsigned int continuationStack = 0u;
        checkOptix(optixUtilComputeStackSizes(&stackSizes, 1u, 0u, 0u, &directCallableTraversal, &directCallableState,
                                              &continuationStack),
                   "optixUtilComputeStackSizes");
        checkOptix(
            optixPipelineSetStackSize(pipeline, directCallableTraversal, directCallableState, continuationStack, 1u),
            "optixPipelineSetStackSize");

        EmptySbtRecord raygenRecord{};
        EmptySbtRecord hybridRaygenRecord{};
        EmptySbtRecord missRecord{};
        EmptySbtRecord hitgroupRecord{};
        checkOptix(optixSbtRecordPackHeader(raygenPG, &raygenRecord), "optixSbtRecordPackHeader(raygen)");
        checkOptix(optixSbtRecordPackHeader(hybridRaygenPG, &hybridRaygenRecord),
                   "optixSbtRecordPackHeader(hybrid raygen)");
        checkOptix(optixSbtRecordPackHeader(missPG, &missRecord), "optixSbtRecordPackHeader(miss)");
        checkOptix(optixSbtRecordPackHeader(hitgroupPG, &hitgroupRecord), "optixSbtRecordPackHeader(hitgroup)");

        raygenRecordBuf.upload(&raygenRecord, sizeof(raygenRecord));
        hybridRaygenRecordBuf.upload(&hybridRaygenRecord, sizeof(hybridRaygenRecord));
        missRecordBuf.upload(&missRecord, sizeof(missRecord));
        hitgroupRecordBuf.upload(&hitgroupRecord, sizeof(hitgroupRecord));

        sbt = {};
        sbt.raygenRecord = raygenRecordBuf.devicePtr();
        sbt.missRecordBase = missRecordBuf.devicePtr();
        sbt.missRecordStrideInBytes = sizeof(EmptySbtRecord);
        sbt.missRecordCount = 1u;
        sbt.hitgroupRecordBase = hitgroupRecordBuf.devicePtr();
        sbt.hitgroupRecordStrideInBytes = sizeof(EmptySbtRecord);
        sbt.hitgroupRecordCount = 1u;

        hybridSbt = sbt;
        hybridSbt.raygenRecord = hybridRaygenRecordBuf.devicePtr();
    }

    void uploadSceneTextures(const Mesh &mesh) {
        useTextureForColoring = mesh.textureFromImage() ? 1u : 0u;
        useMeshColor = (mesh.getColorsSize() > 0) ? 1u : 0u;
        numTextures = 0u;

        if (!mesh.textureFromImage()) {
            return;
        }

        const auto &images = mesh.getTextures();
        const size_t count = std::min(images.size(), kMaxSceneTextures);
        for (size_t i = 0uz; i < count; ++i) {
            const auto &img = images[i];
            if (img.width <= 0 || img.height <= 0) {
                continue;
            }
            const size_t texelCount = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
            if (img.pixels.size() < texelCount * 3uz) {
                continue;
            }

            std::vector<unsigned char> rgba(texelCount * 4uz, 255u);
            for (size_t p = 0uz; p < texelCount; ++p) {
                rgba[p * 4uz + 0uz] = img.pixels[p * 3uz + 0uz];
                rgba[p * 4uz + 1uz] = img.pixels[p * 3uz + 1uz];
                rgba[p * 4uz + 2uz] = img.pixels[p * 3uz + 2uz];
                rgba[p * 4uz + 3uz] = 255u;
            }

            const cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<uchar4>();
            checkCuda(cudaMallocArray(&sceneTexArrays[i], &channelDesc, static_cast<size_t>(img.width),
                                      static_cast<size_t>(img.height)),
                      "cudaMallocArray(scene texture)");
            const size_t rowBytes = static_cast<size_t>(img.width) * 4uz;
            checkCuda(cudaMemcpy2DToArray(sceneTexArrays[i], 0uz, 0uz, rgba.data(), rowBytes, rowBytes,
                                          static_cast<size_t>(img.height), cudaMemcpyHostToDevice),
                      "cudaMemcpy2DToArray(scene texture)");

            cudaResourceDesc resDesc{};
            resDesc.resType = cudaResourceTypeArray;
            resDesc.res.array.array = sceneTexArrays[i];

            cudaTextureDesc texDesc{};
            texDesc.addressMode[0] = cudaAddressModeWrap;
            texDesc.addressMode[1] = cudaAddressModeWrap;
            texDesc.filterMode = cudaFilterModeLinear;
            texDesc.readMode = cudaReadModeNormalizedFloat;
            texDesc.normalizedCoords = 1;

            checkCuda(cudaCreateTextureObject(&sceneTexObjects[i], &resDesc, &texDesc, nullptr),
                      "cudaCreateTextureObject(scene texture)");
            numTextures++;
        }
    }

    void buildGas(const AppContext &ctx) {
        if (!ctx.scene) {
            throw std::runtime_error("OptiX GAS build failed: scene mesh is null.");
        }

        const auto &pointCloud = ctx.scene->getPointCloud();
        const auto &normals = ctx.scene->getNormalVector();
        const auto &texcoords = ctx.scene->getTextureCoords();
        const auto &colors = ctx.scene->getColors();
        const auto &srcIndices = ctx.scene->getIndices();
        const size_t numVertices = pointCloud.size() / 3uz;
        const size_t triCount = srcIndices.size() / 3uz;

        if (numVertices < 3uz || triCount == 0uz) {
            throw std::runtime_error("OptiX GAS build failed: scene mesh has insufficient geometry.");
        }

        std::vector<RtVertex> packedVertices(numVertices);
        for (size_t i = 0uz; i < numVertices; ++i) {
            const size_t base = i * 3uz;
            const float px = pointCloud[base + 0uz];
            const float py = pointCloud[base + 1uz];
            const float pz = pointCloud[base + 2uz];

            float nx = 0.0f;
            float ny = 1.0f;
            float nz = 0.0f;
            if (base + 2uz < normals.size()) {
                nx = normals[base + 0uz];
                ny = normals[base + 1uz];
                nz = normals[base + 2uz];
            }

            float u = 0.0f;
            float v = 0.0f;
            float texId = 0.0f;
            if (base + 2uz < texcoords.size()) {
                u = texcoords[base + 0uz];
                v = texcoords[base + 1uz];
                texId = texcoords[base + 2uz];
            }

            float cr = 0.0f;
            float cg = 0.0f;
            float cb = 0.0f;
            if (base + 2uz < colors.size()) {
                cr = colors[base + 0uz];
                cg = colors[base + 1uz];
                cb = colors[base + 2uz];
            }

            packedVertices[i] = RtVertex{
                .posNormalX = make_float4(px, py, pz, nx),
                .normalYZUvXY = make_float4(ny, nz, u, v),
                .uvZColor = make_float4(texId, cr, cg, cb),
            };
        }

        std::vector<uint4> packedIndices;
        packedIndices.reserve(triCount);
        for (size_t i = 0uz; i < triCount; ++i) {
            const size_t base = i * 3uz;
            if (srcIndices[base + 0uz] < 0 || srcIndices[base + 1uz] < 0 || srcIndices[base + 2uz] < 0) {
                throw std::runtime_error("OptiX GAS build failed: negative triangle index encountered.");
            }
            packedIndices.push_back(make_uint4(static_cast<std::uint32_t>(srcIndices[base + 0uz]),
                                               static_cast<std::uint32_t>(srcIndices[base + 1uz]),
                                               static_cast<std::uint32_t>(srcIndices[base + 2uz]), 0u));
        }

        vertexBuf.upload(packedVertices.data(), packedVertices.size() * sizeof(RtVertex));
        indexBuf.upload(packedIndices.data(), packedIndices.size() * sizeof(uint4));
        gasNumVertices = static_cast<unsigned int>(numVertices);
        gasTriCount = static_cast<unsigned int>(triCount);

        uploadSceneTextures(*ctx.scene);

        const CUdeviceptr vertexPtr = vertexBuf.devicePtr();
        const std::array<unsigned int, 1> triangleFlags{OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT};

        OptixBuildInput buildInput{};
        buildInput.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        buildInput.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        buildInput.triangleArray.vertexStrideInBytes = sizeof(RtVertex);
        buildInput.triangleArray.numVertices = gasNumVertices;
        buildInput.triangleArray.vertexBuffers = &vertexPtr;
        buildInput.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        buildInput.triangleArray.indexStrideInBytes = sizeof(uint4);
        buildInput.triangleArray.numIndexTriplets = gasTriCount;
        buildInput.triangleArray.indexBuffer = indexBuf.devicePtr();
        buildInput.triangleArray.flags = triangleFlags.data();
        buildInput.triangleArray.numSbtRecords = 1u;

        OptixAccelBuildOptions accelOptions{};
        accelOptions.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
        accelOptions.operation = OPTIX_BUILD_OPERATION_BUILD;

        OptixAccelBufferSizes gasBufferSizes{};
        checkOptix(optixAccelComputeMemoryUsage(optixContext, &accelOptions, &buildInput, 1u, &gasBufferSizes),
                   "optixAccelComputeMemoryUsage");

        DeviceBuffer tempBuf;
        tempBuf.allocate(gasBufferSizes.tempSizeInBytes);
        gasOutputBuffer.allocate(gasBufferSizes.outputSizeInBytes);
        gasUpdateTempBuf.allocate(std::max<size_t>(gasBufferSizes.tempUpdateSizeInBytes, 16uz));

        checkOptix(optixAccelBuild(optixContext, stream, &accelOptions, &buildInput, 1u, tempBuf.devicePtr(),
                                   tempBuf.sizeBytes, gasOutputBuffer.devicePtr(), gasOutputBuffer.sizeBytes,
                                   &gasHandle, nullptr, 0u),
                   "optixAccelBuild");
        checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(GAS build)");

        const float sceneExtent = glm::length(ctx.sceneMaxBounds - ctx.sceneMinBounds);
        rayBias = std::max(1e-4f, sceneExtent * 2e-5f);
    }

    void updateGas() {
        const CUdeviceptr vertexPtr = vertexBuf.devicePtr();
        const std::array<unsigned int, 1> triangleFlags{OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT};

        OptixBuildInput buildInput{};
        buildInput.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        buildInput.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        buildInput.triangleArray.vertexStrideInBytes = sizeof(RtVertex);
        buildInput.triangleArray.numVertices = gasNumVertices;
        buildInput.triangleArray.vertexBuffers = &vertexPtr;
        buildInput.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        buildInput.triangleArray.indexStrideInBytes = sizeof(uint4);
        buildInput.triangleArray.numIndexTriplets = gasTriCount;
        buildInput.triangleArray.indexBuffer = indexBuf.devicePtr();
        buildInput.triangleArray.flags = triangleFlags.data();
        buildInput.triangleArray.numSbtRecords = 1u;

        OptixAccelBuildOptions accelOptions{};
        accelOptions.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
        accelOptions.operation = OPTIX_BUILD_OPERATION_UPDATE;

        checkCuda(cudaEventRecord(gasStartEvent, stream), "cudaEventRecord(gasStart)");
        checkOptix(optixAccelBuild(optixContext, stream, &accelOptions, &buildInput, 1u, gasUpdateTempBuf.devicePtr(),
                                   gasUpdateTempBuf.sizeBytes, gasOutputBuffer.devicePtr(), gasOutputBuffer.sizeBytes,
                                   &gasHandle, nullptr, 0u),
                   "optixAccelBuild(update)");
        checkCuda(cudaEventRecord(gasEndEvent, stream), "cudaEventRecord(gasEnd)");
        gasUpdateRecorded = true;
    }

    void initHybridGlPipeline() {
        if (!hybridShadowMapDepth) {
            hybridShadowMapDepth.createDepth32F(kHybridShadowMapSize, kHybridShadowMapSize);
            hybridShadowDepthFbo.create(hybridShadowMapDepth.id(), {}, true);
        }
        if (!hybridClassifyShader) {
            hybridClassifyShader = ShaderProgram::load("Shaders/RayTracing/HybridClassifyForward.vert",
                                                       "Shaders/RayTracing/HybridClassifyForward.frag");
        }
        if (!hybridResolveShader) {
            hybridResolveShader =
                ShaderProgram::load("Shaders/RayTracing/HybridResolve.vert", "Shaders/RayTracing/HybridResolve.frag");
        }
        if (hybridResolveVao == 0u) {
            glCreateVertexArrays(1, &hybridResolveVao);
        }
    }

#ifdef _WIN32
    void ensureD3D12Device() {
        if (d3d12Device) {
            return;
        }
        if (cudaDevProp.luidDeviceNodeMask == 0u) {
            throw std::runtime_error("CUDA device does not expose a valid Win32 LUID.");
        }

        if (glGetUnsignedBytevEXT != nullptr) {
            drainGlErrors();
            std::array<GLubyte, GL_LUID_SIZE_EXT> glLuid{};
            glGetUnsignedBytevEXT(GL_DEVICE_LUID_EXT, glLuid.data());
            if (glGetError() == GL_NO_ERROR) {
                if (std::memcmp(glLuid.data(), cudaDevProp.luid, GL_LUID_SIZE_EXT) != 0) {
                    throw std::runtime_error("OpenGL and CUDA device LUIDs do not match.");
                }
            }
        }

        if (dxgiModule == nullptr) {
            dxgiModule = LoadLibraryA("dxgi.dll");
            if (dxgiModule == nullptr) {
                throw std::runtime_error("Failed to load dxgi.dll.");
            }
        }
        if (d3d12Module == nullptr) {
            d3d12Module = LoadLibraryA("d3d12.dll");
            if (d3d12Module == nullptr) {
                throw std::runtime_error("Failed to load d3d12.dll.");
            }
        }

        const auto createFactoryFn =
            reinterpret_cast<PFNCreateDXGIFactory1>(GetProcAddress(dxgiModule, "CreateDXGIFactory1"));
        const auto createDeviceFn =
            reinterpret_cast<PFND3D12CreateDevice>(GetProcAddress(d3d12Module, "D3D12CreateDevice"));
        if (createFactoryFn == nullptr || createDeviceFn == nullptr) {
            throw std::runtime_error("Failed to resolve DXGI/D3D12 entry points.");
        }

        Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
        if (FAILED(createFactoryFn(IID_PPV_ARGS(&factory)))) {
            throw std::runtime_error("CreateDXGIFactory1 failed.");
        }

        Microsoft::WRL::ComPtr<IDXGIAdapter1> matchedAdapter;
        for (UINT idx = 0u;; ++idx) {
            Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
            if (factory->EnumAdapters1(idx, &adapter) == DXGI_ERROR_NOT_FOUND) {
                break;
            }
            DXGI_ADAPTER_DESC1 desc{};
            if (FAILED(adapter->GetDesc1(&desc))) {
                continue;
            }
            if (std::memcmp(&desc.AdapterLuid, cudaDevProp.luid, sizeof(desc.AdapterLuid)) == 0) {
                matchedAdapter = std::move(adapter);
                break;
            }
        }

        if (!matchedAdapter) {
            throw std::runtime_error("No DXGI adapter matched the CUDA device LUID.");
        }

        if (FAILED(createDeviceFn(matchedAdapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3d12Device)))) {
            throw std::runtime_error("D3D12CreateDevice failed.");
        }
    }

    void createSharedD3D12Texture(SharedD3D12Texture &out, int width, int height, DXGI_FORMAT dxgiFormat,
                                  GLenum glInternalFormat, const cudaChannelFormatDesc &channelDesc,
                                  unsigned int cudaMipFlags) {
        out.reset();

        D3D12_HEAP_PROPERTIES heapProps{};
        heapProps.Type = D3D12_HEAP_TYPE_DEFAULT;

        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = static_cast<UINT64>(width);
        desc.Height = static_cast<UINT>(height);
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = dxgiFormat;
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
        desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        const D3D12_RESOURCE_ALLOCATION_INFO allocInfo = d3d12Device->GetResourceAllocationInfo(0, 1, &desc);
        if (allocInfo.SizeInBytes == 0u) {
            throw std::runtime_error("D3D12 GetResourceAllocationInfo returned 0 bytes.");
        }

        const HRESULT hr =
            d3d12Device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_SHARED, &desc, D3D12_RESOURCE_STATE_COMMON,
                                                 nullptr, IID_PPV_ARGS(&out.d3dResource));
        if (FAILED(hr)) {
            throw std::runtime_error(
                std::format("D3D12 CreateCommittedResource failed (hr=0x{:x}).", static_cast<unsigned int>(hr)));
        }

        HANDLE rawHandle = nullptr;
        const HRESULT shHr =
            d3d12Device->CreateSharedHandle(out.d3dResource.Get(), nullptr, GENERIC_ALL, nullptr, &rawHandle);
        if (FAILED(shHr) || rawHandle == nullptr) {
            throw std::runtime_error(
                std::format("D3D12 CreateSharedHandle failed (hr=0x{:x}).", static_cast<unsigned int>(shHr)));
        }
        UniqueWinHandle sharedHandle(rawHandle);

        drainGlErrors();
        glCreateMemoryObjectsEXT(1, &out.glMemObj);
        GLint dedicated = GL_TRUE;
        glMemoryObjectParameterivEXT(out.glMemObj, GL_DEDICATED_MEMORY_OBJECT_EXT, &dedicated);
        glImportMemoryWin32HandleEXT(out.glMemObj, allocInfo.SizeInBytes, GL_HANDLE_TYPE_D3D12_RESOURCE_EXT,
                                     sharedHandle.get());
        checkGlError("glImportMemoryWin32HandleEXT");

        glCreateTextures(GL_TEXTURE_2D, 1, &out.glTex);
        glTextureParameteri(out.glTex, GL_TEXTURE_TILING_EXT, GL_OPTIMAL_TILING_EXT);
        glTextureStorageMem2DEXT(out.glTex, 1, glInternalFormat, width, height, out.glMemObj, 0);
        glTextureParameteri(out.glTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTextureParameteri(out.glTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTextureParameteri(out.glTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTextureParameteri(out.glTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        checkGlError("glTextureStorageMem2DEXT");

        cudaExternalMemoryHandleDesc extMemDesc{};
        extMemDesc.type = cudaExternalMemoryHandleTypeD3D12Resource;
        extMemDesc.handle.win32.handle = sharedHandle.get();
        extMemDesc.size = allocInfo.SizeInBytes;
        extMemDesc.flags = cudaExternalMemoryDedicated;
        checkCuda(cudaImportExternalMemory(&out.cudaExtMem, &extMemDesc), "cudaImportExternalMemory");

        cudaExternalMemoryMipmappedArrayDesc mipDesc{};
        mipDesc.offset = 0;
        mipDesc.formatDesc = channelDesc;
        mipDesc.extent = make_cudaExtent(static_cast<size_t>(width), static_cast<size_t>(height), 0uz);
        mipDesc.flags = cudaMipFlags;
        mipDesc.numLevels = 1u;
        checkCuda(cudaExternalMemoryGetMappedMipmappedArray(&out.cudaMipArray, out.cudaExtMem, &mipDesc),
                  "cudaExternalMemoryGetMappedMipmappedArray");
        checkCuda(cudaGetMipmappedArrayLevel(&out.cudaLevelArray, out.cudaMipArray, 0u), "cudaGetMipmappedArrayLevel");
    }

    void createSharedD3D12Buffer(SharedD3D12Buffer &out, size_t sizeBytes) {
        out.reset();

        D3D12_HEAP_PROPERTIES heapProps{};
        heapProps.Type = D3D12_HEAP_TYPE_DEFAULT;

        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = static_cast<UINT64>(sizeBytes);
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_UNKNOWN;
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        const HRESULT hr =
            d3d12Device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_SHARED, &desc, D3D12_RESOURCE_STATE_COMMON,
                                                 nullptr, IID_PPV_ARGS(&out.d3dResource));
        if (FAILED(hr)) {
            throw std::runtime_error(std::format("D3D12 CreateCommittedResource(buffer) failed (hr=0x{:x}).",
                                                 static_cast<unsigned int>(hr)));
        }

        HANDLE rawHandle = nullptr;
        const HRESULT shHr =
            d3d12Device->CreateSharedHandle(out.d3dResource.Get(), nullptr, GENERIC_ALL, nullptr, &rawHandle);
        if (FAILED(shHr) || rawHandle == nullptr) {
            throw std::runtime_error(
                std::format("D3D12 CreateSharedHandle(buffer) failed (hr=0x{:x}).", static_cast<unsigned int>(shHr)));
        }
        UniqueWinHandle sharedHandle(rawHandle);

        drainGlErrors();
        glCreateMemoryObjectsEXT(1, &out.glMemObj);
        GLint dedicated = GL_TRUE;
        glMemoryObjectParameterivEXT(out.glMemObj, GL_DEDICATED_MEMORY_OBJECT_EXT, &dedicated);
        glImportMemoryWin32HandleEXT(out.glMemObj, static_cast<GLuint64>(sizeBytes), GL_HANDLE_TYPE_D3D12_RESOURCE_EXT,
                                     sharedHandle.get());
        checkGlError("glImportMemoryWin32HandleEXT(buffer)");

        glCreateBuffers(1, &out.glBuf);
        glNamedBufferStorageMemEXT(out.glBuf, static_cast<GLsizeiptr>(sizeBytes), out.glMemObj, 0);
        checkGlError("glNamedBufferStorageMemEXT(hybrid buffer)");

        cudaExternalMemoryHandleDesc extMemDesc{};
        extMemDesc.type = cudaExternalMemoryHandleTypeD3D12Resource;
        extMemDesc.handle.win32.handle = sharedHandle.get();
        extMemDesc.size = sizeBytes;
        extMemDesc.flags = cudaExternalMemoryDedicated;
        checkCuda(cudaImportExternalMemory(&out.cudaExtMem, &extMemDesc), "cudaImportExternalMemory(buffer)");

        cudaExternalMemoryBufferDesc bufDesc{};
        bufDesc.offset = 0;
        bufDesc.size = sizeBytes;
        bufDesc.flags = 0u;
        checkCuda(cudaExternalMemoryGetMappedBuffer(&out.cudaDevPtr, out.cudaExtMem, &bufDesc),
                  "cudaExternalMemoryGetMappedBuffer(hybrid buffer)");
    }

    void initHybridExternalInterop(const AppContext &ctx) {
        hybridLayout = computeHybridLayout(ctx.windowWidth, ctx.windowHeight);
        createSharedD3D12Buffer(sharedHybridBuf, hybridLayout.totalBytes);
        hybridGlBuf = sharedHybridBuf.glBuf;
        initHybridGlPipeline();
        hasHybridResources = true;
    }

    bool tryInitExternalInterop(const AppContext &ctx, bool needHybrid) {
        if (externalInteropFailed || !hasExternalMemoryAndSemaphoreExtensions()) {
            return false;
        }
        try {
            ensureD3D12Device();

            fenceValue = 0u;
            const HRESULT fenceHr = d3d12Device->CreateFence(0u, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&d3d12Fence));
            if (FAILED(fenceHr)) {
                throw std::runtime_error(
                    std::format("D3D12 CreateFence failed (hr=0x{:x}).", static_cast<unsigned int>(fenceHr)));
            }

            HANDLE rawFenceHandle = nullptr;
            const HRESULT fshHr =
                d3d12Device->CreateSharedHandle(d3d12Fence.Get(), nullptr, GENERIC_ALL, nullptr, &rawFenceHandle);
            if (FAILED(fshHr) || rawFenceHandle == nullptr) {
                throw std::runtime_error(std::format("D3D12 CreateSharedHandle(fence) failed (hr=0x{:x}).",
                                                     static_cast<unsigned int>(fshHr)));
            }
            UniqueWinHandle fenceHandle(rawFenceHandle);

            drainGlErrors();
            glGenSemaphoresEXT(1, &glSem);
            glImportSemaphoreWin32HandleEXT(glSem, GL_HANDLE_TYPE_D3D12_FENCE_EXT, fenceHandle.get());
            checkGlError("glImportSemaphoreWin32HandleEXT");

            cudaExternalSemaphoreHandleDesc semDesc{};
            semDesc.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
            semDesc.handle.win32.handle = fenceHandle.get();
            semDesc.flags = 0u;
            checkCuda(cudaImportExternalSemaphore(&cudaExtSem, &semDesc), "cudaImportExternalSemaphore");

            const cudaChannelFormatDesc outChan = cudaCreateChannelDesc<uchar4>();
            createSharedD3D12Texture(sharedOutputTex, ctx.windowWidth, ctx.windowHeight, DXGI_FORMAT_R8G8B8A8_UNORM,
                                     GL_RGBA8, outChan, cudaArraySurfaceLoadStore | cudaArrayColorAttachment);
            outputTex = sharedOutputTex.glTex;

            cudaResourceDesc outResDesc{};
            outResDesc.resType = cudaResourceTypeArray;
            outResDesc.res.array.array = sharedOutputTex.cudaLevelArray;
            checkCuda(cudaCreateSurfaceObject(&outputSurface, &outResDesc), "cudaCreateSurfaceObject(output)");

            glCreateFramebuffers(1, &blitFbo);
            glNamedFramebufferTexture(blitFbo, GL_COLOR_ATTACHMENT0, outputTex, 0);
            glNamedFramebufferReadBuffer(blitFbo, GL_COLOR_ATTACHMENT0);
            const GLenum status = glCheckNamedFramebufferStatus(blitFbo, GL_FRAMEBUFFER);
            if (status != GL_FRAMEBUFFER_COMPLETE) {
                throw std::runtime_error(std::format("External output blit FBO incomplete (status=0x{:x})", status));
            }

            if (needHybrid) {
                initHybridExternalInterop(ctx);
            }

            useExternalInterop = true;
            writingDirectToOutputFbo = false;
            registeredWidth = ctx.windowWidth;
            registeredHeight = ctx.windowHeight;
            registeredOutputFbo = ctx.outputFBO;
            interopInitialized = true;
            return true;
        } catch (const std::exception &e) {
            std::println(stderr,
                         "[RayTracing] External Memory/Semaphore interop unavailable ({}); falling back to "
                         "cudaGraphicsGLRegisterImage.",
                         e.what());
            externalInteropFailed = true;
            destroyInterop();
            return false;
        }
    }
#endif

    void initHybridFallbackInterop(const AppContext &ctx) {
        unregisterCudaResource(hybridBufResource);
        deleteGlBuffer(hybridGlBuf);

        hybridLayout = computeHybridLayout(ctx.windowWidth, ctx.windowHeight);
        glCreateBuffers(1, &hybridGlBuf);
        glNamedBufferData(hybridGlBuf, static_cast<GLsizeiptr>(hybridLayout.totalBytes), nullptr, GL_DYNAMIC_COPY);

        checkCuda(cudaGraphicsGLRegisterBuffer(&hybridBufResource, hybridGlBuf, cudaGraphicsRegisterFlagsNone),
                  "cudaGraphicsGLRegisterBuffer(hybridGlBuf)");

        initHybridGlPipeline();
        hasHybridResources = true;
    }

    void initFallbackInterop(const AppContext &ctx, bool needHybrid) {
        writingDirectToOutputFbo = false;
        if (ctx.outputFBO != 0u) {
            GLint objType = GL_NONE;
            glGetNamedFramebufferAttachmentParameteriv(ctx.outputFBO, GL_COLOR_ATTACHMENT0,
                                                       GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &objType);
            if (objType == GL_TEXTURE) {
                GLint texName = 0;
                glGetNamedFramebufferAttachmentParameteriv(ctx.outputFBO, GL_COLOR_ATTACHMENT0,
                                                           GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &texName);
                if (texName > 0) {
                    GLint target = 0;
                    GLint internalFmt = 0;
                    GLint texW = 0;
                    GLint texH = 0;
                    const auto texId = static_cast<GLuint>(texName);
                    glGetTextureParameteriv(texId, GL_TEXTURE_TARGET, &target);
                    glGetTextureLevelParameteriv(texId, 0, GL_TEXTURE_INTERNAL_FORMAT, &internalFmt);
                    glGetTextureLevelParameteriv(texId, 0, GL_TEXTURE_WIDTH, &texW);
                    glGetTextureLevelParameteriv(texId, 0, GL_TEXTURE_HEIGHT, &texH);
                    if (target == GL_TEXTURE_2D && internalFmt == GL_RGBA8 && texW == ctx.windowWidth &&
                        texH == ctx.windowHeight) {
                        checkCuda(cudaGraphicsGLRegisterImage(&outputImageResource, texId, GL_TEXTURE_2D,
                                                              cudaGraphicsRegisterFlagsSurfaceLoadStore),
                                  "cudaGraphicsGLRegisterImage(outputFBO color)");
                        writingDirectToOutputFbo = true;
                    }
                }
            }
        }

        if (!writingDirectToOutputFbo) {
            glCreateTextures(GL_TEXTURE_2D, 1, &outputTex);
            glTextureStorage2D(outputTex, 1, GL_RGBA8, ctx.windowWidth, ctx.windowHeight);
            glTextureParameteri(outputTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTextureParameteri(outputTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTextureParameteri(outputTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTextureParameteri(outputTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

            glCreateFramebuffers(1, &blitFbo);
            glNamedFramebufferTexture(blitFbo, GL_COLOR_ATTACHMENT0, outputTex, 0);
            glNamedFramebufferReadBuffer(blitFbo, GL_COLOR_ATTACHMENT0);

            checkCuda(cudaGraphicsGLRegisterImage(&outputImageResource, outputTex, GL_TEXTURE_2D,
                                                  cudaGraphicsRegisterFlagsSurfaceLoadStore),
                      "cudaGraphicsGLRegisterImage(outputTex)");
        }

        if (needHybrid) {
            initHybridFallbackInterop(ctx);
        }

        useExternalInterop = false;
        registeredWidth = ctx.windowWidth;
        registeredHeight = ctx.windowHeight;
        registeredOutputFbo = ctx.outputFBO;
        interopInitialized = true;
    }

    void destroyInterop() noexcept {
        glFinish();
        if (stream != nullptr) {
            cudaStreamSynchronize(stream);
        }

        destroyLeakMaskTextures();
        unregisterCudaResource(hybridBufResource);
        unregisterCudaResource(outputImageResource);

        deleteGlFramebuffer(blitFbo);

#ifdef _WIN32
        destroySurfObject(outputSurface);
        if (useExternalInterop) {
            // sharedOutputTex / sharedHybridBuf own outputTex / hybridGlBuf.
            outputTex = 0u;
            hybridGlBuf = 0u;
        }
        sharedHybridBuf.reset();
        sharedOutputTex.reset();
        destroyExternalSemaphore(cudaExtSem);
        deleteGlSemaphore(glSem);
        d3d12Fence.Reset();
        fenceValue = 0u;
#endif

        deleteGlBuffer(hybridGlBuf);
        deleteGlTexture(outputTex);

        useExternalInterop = false;
        writingDirectToOutputFbo = false;
        hasHybridResources = false;
        hybridLayout = {};
        interopInitialized = false;
        registeredWidth = 0;
        registeredHeight = 0;
        registeredOutputFbo = 0u;
    }

    void ensureInteropRegistered(const AppContext &ctx, bool needHybrid) {
        if (interopInitialized && registeredWidth == ctx.windowWidth && registeredHeight == ctx.windowHeight &&
            (useExternalInterop || registeredOutputFbo == ctx.outputFBO)) {
            if (!needHybrid || hasHybridResources) {
                return;
            }
            glFinish();
            if (stream != nullptr) {
                cudaStreamSynchronize(stream);
            }
#ifdef _WIN32
            if (useExternalInterop) {
                try {
                    initHybridExternalInterop(ctx);
                    return;
                } catch (const std::exception &e) {
                    std::println(stderr,
                                 "[RayTracing] Hybrid external buffer creation failed ({}); falling back to "
                                 "cudaGraphicsGLRegisterBuffer.",
                                 e.what());
                    externalInteropFailed = true;
                    destroyInterop();
                    initFallbackInterop(ctx, true);
                    return;
                }
            }
#endif
            initHybridFallbackInterop(ctx);
            return;
        }

        destroyInterop();

#ifdef _WIN32
        if (tryInitExternalInterop(ctx, needHybrid)) {
            return;
        }
#endif
        initFallbackInterop(ctx, needHybrid);
    }

    void cleanup() noexcept {
        destroyInterop();
        leakResolveShader.reset();
        leakClassifyShader.reset();
        deleteGlVertexArray(hybridResolveVao);
        hybridResolveShader.reset();
        hybridClassifyShader.reset();
        hybridShadowDepthFbo.reset();
        hybridShadowMapDepth.reset();

#ifdef _WIN32
        d3d12Device.Reset();
        if (d3d12Module != nullptr) {
            FreeLibrary(std::exchange(d3d12Module, nullptr));
        }
        if (dxgiModule != nullptr) {
            FreeLibrary(std::exchange(dxgiModule, nullptr));
        }
#endif

        for (size_t i = 0uz; i < kMaxSceneTextures; ++i) {
            destroyTexObject(sceneTexObjects[i]);
            freeCudaArray(sceneTexArrays[i]);
        }
        numTextures = 0u;

        launchParamsBuf.reset();
        if (hostLaunchParams != nullptr) {
            cudaFreeHost(std::exchange(hostLaunchParams, nullptr));
        }

        gasUpdateTempBuf.reset();
        gasOutputBuffer.reset();
        gasHandle = 0;
        gasNumVertices = 0u;
        gasTriCount = 0u;
        gasUpdateRecorded = false;

        indexBuf.reset();
        vertexBuf.reset();

        raygenRecordBuf.reset();
        hybridRaygenRecordBuf.reset();
        missRecordBuf.reset();
        hitgroupRecordBuf.reset();
        sbt = {};
        hybridSbt = {};

        if (pipeline != nullptr) {
            optixPipelineDestroy(std::exchange(pipeline, nullptr));
        }
        if (hitgroupPG != nullptr) {
            optixProgramGroupDestroy(std::exchange(hitgroupPG, nullptr));
        }
        if (missPG != nullptr) {
            optixProgramGroupDestroy(std::exchange(missPG, nullptr));
        }
        if (hybridRaygenPG != nullptr) {
            optixProgramGroupDestroy(std::exchange(hybridRaygenPG, nullptr));
        }
        if (raygenPG != nullptr) {
            optixProgramGroupDestroy(std::exchange(raygenPG, nullptr));
        }
        if (optixModule != nullptr) {
            optixModuleDestroy(std::exchange(optixModule, nullptr));
        }
        if (optixContext != nullptr) {
            optixDeviceContextDestroy(std::exchange(optixContext, nullptr));
        }
        if (gasEndEvent != nullptr) {
            cudaEventDestroy(std::exchange(gasEndEvent, nullptr));
        }
        if (gasStartEvent != nullptr) {
            cudaEventDestroy(std::exchange(gasStartEvent, nullptr));
        }
        if (stream != nullptr) {
            cudaStreamDestroy(std::exchange(stream, nullptr));
        }

        initialized = false;
    }

    void renderHybridClassifyPasses(const AppContext &ctx, const glm::mat4 &mvp, const glm::mat4 &mv,
                                    const glm::mat3 &normalMatrix, const glm::mat4 &model, const glm::vec3 &lightWorld,
                                    const glm::vec3 &lightObj, const glm::vec3 &lightEye) const {
        // Pass 1: 2048x2048 depth-only shadow map for fast edge classification.
        const glm::mat4 lightProj = glm::perspective(glm::radians(ctx.fov), 1.0f, ctx.zNear, ctx.zFar);
        const glm::mat4 lightView = glm::lookAt(lightWorld, ctx.lightAt, ctx.lightUp);
        const glm::mat4 lightMVP = lightProj * lightView * model;

        beginShadowPrepGpuTiming();
        hybridShadowDepthFbo.bind();
        glViewport(0, 0, kHybridShadowMapSize, kHybridShadowMapSize);
        glDisable(GL_BLEND);
        glDisable(GL_CULL_FACE);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glDepthFunc(GL_LESS);
        glPolygonOffset(1.5f, 4.0f);
        glEnable(GL_POLYGON_OFFSET_FILL);
        glClear(GL_DEPTH_BUFFER_BIT);

        ctx.commonDepthOnlyShader.use();
        ctx.commonDepthOnlyShader.setUniform("MVP", lightMVP);
        ctx.sceneBuffers.drawGeometryOnly();
        glDisable(GL_POLYGON_OFFSET_FILL);
        endShadowPrepGpuTiming();

        // Pass 2a: Camera depth pre-pass into outputFBO so Pass 2b runs strictly once per visible pixel.
        glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
        glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
        glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthMask(GL_TRUE);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        ctx.commonDepthOnlyShader.setUniform("MVP", mvp);
        ctx.sceneBuffers.drawGeometryOnly();
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

        // Pass 2b: Reset indirect draw header, classify pixels against hole-free 4-tap bilinear receiver-plane PCF, and
        // warp-compact 16-byte shadow rays via GL_KHR_shader_subgroup_ballot.
        constexpr std::array<GLuint, 4> kInitCmd{0u, 1u, 0u, 0u};
        glClearNamedBufferSubData(hybridGlBuf, GL_RGBA32UI, 0, 16, GL_RGBA_INTEGER, GL_UNSIGNED_INT, kInitCmd.data());
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0u, hybridGlBuf, 0, 16);
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 1u, hybridGlBuf, static_cast<GLintptr>(hybridLayout.raysOffset),
                          static_cast<GLsizeiptr>(hybridLayout.raysBytes));
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2u, hybridGlBuf, static_cast<GLintptr>(hybridLayout.pixelsOffset),
                          static_cast<GLsizeiptr>(hybridLayout.pixelsBytes));

        glDepthFunc(GL_EQUAL);
        glDepthMask(GL_FALSE);
        hybridClassifyShader.use();
        hybridClassifyShader.setUniform("MVP", mvp);
        hybridClassifyShader.setUniform("MV", mv);
        hybridClassifyShader.setUniform("normalMatrix", normalMatrix);
        hybridClassifyShader.setUniform("lightMVP", makeBiasMatrix() * lightMVP);
        hybridClassifyShader.setUniform("lightPosition", lightEye);
        hybridClassifyShader.setUniform("lightPosObj", lightObj);
        hybridClassifyShader.setUniform("shadowIntensity", ctx.shadowIntensity);
        hybridClassifyShader.setUniform("rayBias", rayBias);
        hybridClassifyShader.setUniform("shadowMapTexelSize", 1.0f / static_cast<float>(kHybridShadowMapSize));
        const GLint maxRaysLoc = hybridClassifyShader.uniformLocation("maxBoundaryRays");
        if (maxRaysLoc != -1) {
            glUniform1ui(maxRaysLoc, hybridLayout.maxBoundaryRays);
        }
        hybridClassifyShader.bindTexture(14, "shadowMapCompare", hybridShadowMapDepth.id());
        ctx.pcfSampler.bind(14u);
        ctx.sceneBuffers.draw(hybridClassifyShader, *ctx.scene, ctx.sceneTextures);

        glBindSampler(14u, 0u);
        ShaderProgram::unbind();
        glDepthFunc(GL_LESS);
        glDepthMask(GL_TRUE);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    void resolveHybridBoundaryPixels(const AppContext &ctx) const {
        // Pass 4: Indirect GL_POINTS resolve overwrites only lit boundary pixels directly in ctx.outputFBO.
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
        glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
        glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glDisable(GL_BLEND);
        glDisable(GL_PROGRAM_POINT_SIZE);
        glPointSize(1.0f);

        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2u, hybridGlBuf, static_cast<GLintptr>(hybridLayout.pixelsOffset),
                          static_cast<GLsizeiptr>(hybridLayout.pixelsBytes));
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 3u, hybridGlBuf, static_cast<GLintptr>(hybridLayout.flagsOffset),
                          static_cast<GLsizeiptr>(hybridLayout.flagsBytes));
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, hybridGlBuf);

        hybridResolveShader.use();
        hybridResolveShader.setUniform("invResolution", glm::vec2(1.0f / static_cast<float>(ctx.windowWidth),
                                                                  1.0f / static_cast<float>(ctx.windowHeight)));
        glBindVertexArray(hybridResolveVao);
        glDrawArraysIndirect(GL_POINTS, nullptr);

        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
        ShaderProgram::unbind();
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
    }

    void resetLeakTracingHistory() noexcept {
        leakHasPrevFrame = false;
        leakFrameIndex = 0u;
        leakCurrIdx = 0;
    }

    void destroyLeakMaskTextures() noexcept {
        for (GLuint &tex : leakMaskTex) {
            deleteGlTexture(tex);
        }
        leakMaskWidth = 0;
        leakMaskHeight = 0;
        resetLeakTracingHistory();
    }

    void ensureLeakTracingResources(const AppContext &ctx) {
        if (!leakClassifyShader) {
            leakClassifyShader = ShaderProgram::load("Shaders/RayTracing/HybridClassifyForward.vert",
                                                     "Shaders/RayTracing/LeakTracingClassify.frag");
        }
        if (!leakResolveShader) {
            leakResolveShader = ShaderProgram::load("Shaders/RayTracing/HybridResolve.vert",
                                                    "Shaders/RayTracing/LeakTracingResolve.frag");
        }
        if (leakMaskTex[0] == 0u || leakMaskWidth != ctx.windowWidth || leakMaskHeight != ctx.windowHeight) {
            destroyLeakMaskTextures();
            constexpr GLuint kZero = 0u;
            for (GLuint &tex : leakMaskTex) {
                glCreateTextures(GL_TEXTURE_2D, 1, &tex);
                glTextureStorage2D(tex, 1, GL_R32UI, ctx.windowWidth, ctx.windowHeight);
                glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                glTextureParameteri(tex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTextureParameteri(tex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                glClearTexImage(tex, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &kZero);
            }
            leakMaskWidth = ctx.windowWidth;
            leakMaskHeight = ctx.windowHeight;
        }
    }

    void renderLeakTracingClassifyPasses(const AppContext &ctx, const glm::mat4 &mvp, const glm::mat4 &mv,
                                         const glm::mat3 &normalMatrix, const glm::mat4 &model,
                                         const glm::vec3 &lightWorld, const glm::vec3 &lightObj,
                                         const glm::vec3 &lightEye) const {
        // Pass 1: Unbiased 2048x2048 depth-only shadow map (no polygon offset needed for upper-bound EVSM).
        const glm::mat4 lightProj = glm::perspective(glm::radians(ctx.fov), 1.0f, ctx.zNear, ctx.zFar);
        const glm::mat4 lightView = glm::lookAt(lightWorld, ctx.lightAt, ctx.lightUp);
        const glm::mat4 lightMVP = lightProj * lightView * model;
        const glm::vec2 depthBounds = ctx.computeLightDepthBounds(lightView, model);

        beginShadowPrepGpuTiming();
        hybridShadowDepthFbo.bind();
        glViewport(0, 0, kHybridShadowMapSize, kHybridShadowMapSize);
        glDisable(GL_BLEND);
        glDisable(GL_CULL_FACE);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glDepthFunc(GL_LESS);
        glDisable(GL_POLYGON_OFFSET_FILL);
        glClear(GL_DEPTH_BUFFER_BIT);

        ctx.commonDepthOnlyShader.use();
        ctx.commonDepthOnlyShader.setUniform("MVP", lightMVP);
        ctx.sceneBuffers.drawGeometryOnly();
        endShadowPrepGpuTiming();

        // Pass 2a: Camera depth pre-pass into outputFBO and clear current temporal mask.
        glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
        glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
        glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthMask(GL_TRUE);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        constexpr GLuint kZero = 0u;
        glClearTexImage(leakMaskTex[static_cast<size_t>(leakCurrIdx)], 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &kZero);

        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        ctx.commonDepthOnlyShader.setUniform("MVP", mvp);
        ctx.sceneBuffers.drawGeometryOnly();
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

        // Pass 2b: On-the-fly 2x2 gather LtEVSM classification, temporal ER/RR mask update, and ray compaction.
        constexpr std::array<GLuint, 4> kInitCmd{0u, 1u, 0u, 0u};
        glClearNamedBufferSubData(hybridGlBuf, GL_RGBA32UI, 0, 16, GL_RGBA_INTEGER, GL_UNSIGNED_INT, kInitCmd.data());
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT |
                        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0u, hybridGlBuf, 0, 16);
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 1u, hybridGlBuf, static_cast<GLintptr>(hybridLayout.raysOffset),
                          static_cast<GLsizeiptr>(hybridLayout.raysBytes));
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2u, hybridGlBuf, static_cast<GLintptr>(hybridLayout.pixelsOffset),
                          static_cast<GLsizeiptr>(hybridLayout.pixelsBytes));

        const GLuint currMaskTex = leakMaskTex[static_cast<size_t>(leakCurrIdx)];
        const GLuint prevMaskTex = leakMaskTex[static_cast<size_t>(1 - leakCurrIdx)];
        glBindImageTexture(0u, currMaskTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);

        const bool isDynamicFrame =
            leakHasPrevFrame && (glm::length(lightWorld - leakPrevLightWorld) > 1e-4f || model != leakPrevModel);

        glDepthFunc(GL_EQUAL);
        glDepthMask(GL_FALSE);
        leakClassifyShader.use();
        leakClassifyShader.setUniform("MVP", mvp);
        leakClassifyShader.setUniform("MV", mv);
        leakClassifyShader.setUniform("normalMatrix", normalMatrix);
        leakClassifyShader.setUniform("lightMVP", makeBiasMatrix() * lightMVP);
        leakClassifyShader.setUniform("prevMVP", leakPrevMVP);
        leakClassifyShader.setUniform("lightPosition", lightEye);
        leakClassifyShader.setUniform("lightPosObj", lightObj);
        leakClassifyShader.setUniform("shadowIntensity", ctx.shadowIntensity);
        leakClassifyShader.setUniform("rayBias", rayBias);
        leakClassifyShader.setUniform("shadowMapSize", static_cast<float>(kHybridShadowMapSize));
        leakClassifyShader.setUniform("zNear", ctx.zNear);
        leakClassifyShader.setUniform("zFar", ctx.zFar);
        leakClassifyShader.setUniform("lightDepthMin", depthBounds.x);
        leakClassifyShader.setUniform("lightDepthMax", depthBounds.y);
        leakClassifyShader.setUniform(
            "resolution", glm::vec2(static_cast<float>(ctx.windowWidth), static_cast<float>(ctx.windowHeight)));
        leakClassifyShader.setUniform("invResolution", glm::vec2(1.0f / static_cast<float>(ctx.windowWidth),
                                                                 1.0f / static_cast<float>(ctx.windowHeight)));
        leakClassifyShader.setUniform("hasPrevFrame", leakHasPrevFrame ? 1 : 0);
        leakClassifyShader.setUniform("enableRayRemoval", isDynamicFrame ? 0 : 1);
        if (const GLint frameLoc = leakClassifyShader.uniformLocation("frameIndex"); frameLoc != -1) {
            glUniform1ui(frameLoc, leakFrameIndex);
        }
        if (const GLint maxRaysLoc = leakClassifyShader.uniformLocation("maxBoundaryRays"); maxRaysLoc != -1) {
            glUniform1ui(maxRaysLoc, hybridLayout.maxBoundaryRays);
        }
        leakClassifyShader.bindTexture(13, "leakMaskPrev", prevMaskTex);
        glBindSampler(13u, 0u);
        leakClassifyShader.bindTexture(14, "shadowMapDepth", hybridShadowMapDepth.id());
        glBindSampler(14u, 0u);
        ctx.sceneBuffers.draw(leakClassifyShader, *ctx.scene, ctx.sceneTextures);

        glBindImageTexture(0u, 0u, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);
        ShaderProgram::unbind();
        glDepthFunc(GL_LESS);
        glDepthMask(GL_TRUE);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    }

    void resolveLeakTracingBoundaryPixels(const AppContext &ctx, const glm::mat4 &mvp, const glm::vec3 &lightWorld,
                                          const glm::mat4 &model) {
        // Pass 4: Indirect GL_POINTS resolve overwrites lit boundary pixels and clears RS bit (bit 2) in leakMaskCurr.
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        glBindFramebuffer(GL_FRAMEBUFFER, ctx.outputFBO);
        glViewport(0, 0, ctx.windowWidth, ctx.windowHeight);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glDisable(GL_BLEND);
        glDisable(GL_PROGRAM_POINT_SIZE);
        glPointSize(1.0f);

        const GLuint currMaskTex = leakMaskTex[static_cast<size_t>(leakCurrIdx)];
        glBindImageTexture(0u, currMaskTex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);

        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2u, hybridGlBuf, static_cast<GLintptr>(hybridLayout.pixelsOffset),
                          static_cast<GLsizeiptr>(hybridLayout.pixelsBytes));
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 3u, hybridGlBuf, static_cast<GLintptr>(hybridLayout.flagsOffset),
                          static_cast<GLsizeiptr>(hybridLayout.flagsBytes));
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, hybridGlBuf);

        leakResolveShader.use();
        leakResolveShader.setUniform("invResolution", glm::vec2(1.0f / static_cast<float>(ctx.windowWidth),
                                                                1.0f / static_cast<float>(ctx.windowHeight)));
        glBindVertexArray(hybridResolveVao);
        glDrawArraysIndirect(GL_POINTS, nullptr);

        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
        glBindImageTexture(0u, 0u, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
        ShaderProgram::unbind();
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

        leakCurrIdx = 1 - leakCurrIdx;
        leakPrevMVP = mvp;
        leakPrevLightWorld = lightWorld;
        leakPrevModel = model;
        leakHasPrevFrame = true;
        ++leakFrameIndex;
    }

    void launchPureRtOptix(const AppContext &ctx, cudaSurfaceObject_t surf) {
        hostLaunchParams->outputSurface = surf;
        hostLaunchParams->hybridIndirectCount = nullptr;
        hostLaunchParams->boundaryRays = nullptr;
        hostLaunchParams->boundaryLitFlags = nullptr;

        checkCuda(cudaMemcpyAsync(launchParamsBuf.ptr, hostLaunchParams, sizeof(RayTracingLaunchParams),
                                  cudaMemcpyHostToDevice, stream),
                  "cudaMemcpyAsync(launchParams)");

        checkOptix(optixLaunch(pipeline, stream, launchParamsBuf.devicePtr(), sizeof(RayTracingLaunchParams), &sbt,
                               static_cast<unsigned int>(ctx.windowWidth), static_cast<unsigned int>(ctx.windowHeight),
                               1u),
                   "optixLaunch(pure RT)");
    }

    void launchHybridOptix(void *baseDevPtr, std::uint32_t gridSize) {
        auto *baseBytes = static_cast<std::byte *>(baseDevPtr);
        hostLaunchParams->outputSurface = 0;
        hostLaunchParams->hybridIndirectCount = reinterpret_cast<std::uint32_t *>(baseBytes);
        hostLaunchParams->boundaryRays = reinterpret_cast<const float4 *>(baseBytes + hybridLayout.raysOffset);
        hostLaunchParams->boundaryLitFlags = reinterpret_cast<std::uint32_t *>(baseBytes + hybridLayout.flagsOffset);
        hostLaunchParams->maxBoundaryRays = hybridLayout.maxBoundaryRays;
        hostLaunchParams->hybridGridSize = gridSize;

        checkCuda(cudaMemcpyAsync(launchParamsBuf.ptr, hostLaunchParams, sizeof(RayTracingLaunchParams),
                                  cudaMemcpyHostToDevice, stream),
                  "cudaMemcpyAsync(launchParams hybrid)");

        checkOptix(optixLaunch(pipeline, stream, launchParamsBuf.devicePtr(), sizeof(RayTracingLaunchParams),
                               &hybridSbt, gridSize, 1u, 1u),
                   "optixLaunch(hybrid shadow)");
    }

    void ensureInitializedInternal(AppContext &ctx, bool needHybrid) {
        if (!initialized) {
            try {
                initCudaAndOptix();
                buildPipeline();
                buildGas(ctx);
                launchParamsBuf.allocate(sizeof(RayTracingLaunchParams));
                ensureInteropRegistered(ctx, needHybrid);
                initialized = true;
            } catch (...) {
                cleanup();
                throw;
            }
        } else {
            ensureInteropRegistered(ctx, needHybrid);
        }
    }
};

RayTracingRenderer::RayTracingRenderer() : impl(std::make_unique<Impl>()) {}
RayTracingRenderer::~RayTracingRenderer() {
    cleanup();
}
RayTracingRenderer::RayTracingRenderer(RayTracingRenderer &&) noexcept = default;
RayTracingRenderer &RayTracingRenderer::operator=(RayTracingRenderer &&) noexcept = default;

bool RayTracingRenderer::isSupported() noexcept {
    return true;
}

void RayTracingRenderer::ensureInitialized(AppContext &ctx) {
    const bool needHybrid = (ctx.shadowParams.technique == TechniqueId::HybridRayTracing ||
                             ctx.shadowParams.technique == TechniqueId::LeakTracing);
    impl->ensureInitializedInternal(ctx, needHybrid);
}

void RayTracingRenderer::selectTechnique(AppContext &ctx, TechniqueId technique) {
    ctx.resetAllShadowParams(technique);
    ctx.shadowParams.shadowIntensity = ctx.shadowIntensity;
    if (impl) {
        impl->resetLeakTracingHistory();
    }
}

void RayTracingRenderer::render(AppContext &ctx) {
    const bool isHybrid = (ctx.shadowParams.technique == TechniqueId::HybridRayTracing);
    const bool isLeakTracing = (ctx.shadowParams.technique == TechniqueId::LeakTracing);
    const bool usesHybridDispatch = isHybrid || isLeakTracing;
    impl->ensureInitializedInternal(ctx, usesHybridDispatch);
    if (isLeakTracing) {
        impl->ensureLeakTracingResources(ctx);
    }
    impl->gasUpdateRecorded = false;

    const glm::vec3 lightWorld = ctx.computeLightPosition();
    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    const glm::mat4 mv = view * model;
    const glm::mat4 invMv = glm::inverse(mv);
    const glm::mat4 mvp = proj * mv;
    const glm::mat3 normalMatrix = glm::inverseTranspose(glm::mat3(mv));
    const glm::vec3 lightObj = glm::vec3(glm::inverse(model) * glm::vec4(lightWorld, 1.0f));
    const glm::vec3 lightEye = worldToEyeLightPos(view, lightWorld);

    const float tanHalfFov = std::tan(glm::radians(ctx.fov) * 0.5f);
    const float aspect = static_cast<float>(ctx.windowWidth) / static_cast<float>(ctx.windowHeight);
    const float halfW = tanHalfFov * aspect;
    const float halfH = tanHalfFov;
    const glm::vec3 camOrigin = glm::vec3(invMv * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    const glm::vec3 camDU =
        glm::vec3(invMv * glm::vec4((2.0f * halfW) / static_cast<float>(ctx.windowWidth), 0.0f, 0.0f, 0.0f));
    const glm::vec3 camDV =
        glm::vec3(invMv * glm::vec4(0.0f, (2.0f * halfH) / static_cast<float>(ctx.windowHeight), 0.0f, 0.0f));
    const glm::vec3 camCorner = glm::vec3(invMv * glm::vec4(-halfW, -halfH, -1.0f, 0.0f)) + 0.5f * camDU + 0.5f * camDV;

    RayTracingLaunchParams &lp = *impl->hostLaunchParams;
    lp.traversable = impl->gasHandle;
    lp.vertices = static_cast<const RtVertex *>(impl->vertexBuf.ptr);
    lp.indices = static_cast<const uint4 *>(impl->indexBuf.ptr);
    for (size_t i = 0uz; i < kMaxSceneTextures; ++i) {
        lp.textures[i] = impl->sceneTexObjects[i];
    }
    std::memcpy(lp.mv, glm::value_ptr(mv), sizeof(lp.mv));
    std::memcpy(lp.normalMatrix, glm::value_ptr(normalMatrix), sizeof(lp.normalMatrix));
    lp.camOrigin = make_float3(camOrigin.x, camOrigin.y, camOrigin.z);
    lp.camCorner = make_float3(camCorner.x, camCorner.y, camCorner.z);
    lp.camDU = make_float3(camDU.x, camDU.y, camDU.z);
    lp.camDV = make_float3(camDV.x, camDV.y, camDV.z);
    lp.lightPosObj = make_float3(lightObj.x, lightObj.y, lightObj.z);
    lp.lightPosEye = make_float3(lightEye.x, lightEye.y, lightEye.z);
    lp.zNear = ctx.zNear;
    lp.zFar = ctx.zFar;
    lp.shadowIntensity = ctx.shadowIntensity;
    lp.rayBias = impl->rayBias;
    lp.width = static_cast<std::uint32_t>(ctx.windowWidth);
    lp.height = static_cast<std::uint32_t>(ctx.windowHeight);
    lp.maxBoundaryRays = 0u;
    lp.hybridGridSize = 0u;
    lp.useTextureForColoring = impl->useTextureForColoring;
    lp.useMeshColor = impl->useMeshColor;
    lp.numTextures = impl->numTextures;

    if (usesHybridDispatch) {
        if (isLeakTracing) {
            impl->renderLeakTracingClassifyPasses(ctx, mvp, mv, normalMatrix, model, lightWorld, lightObj, lightEye);
        } else {
            impl->renderHybridClassifyPasses(ctx, mvp, mv, normalMatrix, model, lightWorld, lightObj, lightEye);
        }

        const size_t pixelCount = static_cast<size_t>(ctx.windowWidth) * static_cast<size_t>(ctx.windowHeight);
        const auto gridSize = std::clamp(static_cast<std::uint32_t>(pixelCount / 16uz), 32'768u, 262'144u);

#ifdef _WIN32
        if (impl->useExternalInterop) {
            ++impl->fenceValue;
            glSemaphoreParameterui64vEXT(impl->glSem, GL_D3D12_FENCE_VALUE_EXT, &impl->fenceValue);
            const std::array<GLuint, 1> signalBufs{impl->hybridGlBuf};
            glSignalSemaphoreEXT(impl->glSem, 1u, signalBufs.data(), 0u, nullptr, nullptr);
            glFlush();

            cudaExternalSemaphoreWaitParams waitParams{};
            waitParams.params.fence.value = impl->fenceValue;
            checkCuda(cudaWaitExternalSemaphoresAsync(&impl->cudaExtSem, &waitParams, 1u, impl->stream),
                      "cudaWaitExternalSemaphoresAsync(hybrid)");

            impl->updateGas();
            impl->launchHybridOptix(impl->sharedHybridBuf.cudaDevPtr, gridSize);

            ++impl->fenceValue;
            cudaExternalSemaphoreSignalParams signalParams{};
            signalParams.params.fence.value = impl->fenceValue;
            checkCuda(cudaSignalExternalSemaphoresAsync(&impl->cudaExtSem, &signalParams, 1u, impl->stream),
                      "cudaSignalExternalSemaphoresAsync(hybrid)");

            glSemaphoreParameterui64vEXT(impl->glSem, GL_D3D12_FENCE_VALUE_EXT, &impl->fenceValue);
            const std::array<GLuint, 1> waitBufs{impl->hybridGlBuf};
            glWaitSemaphoreEXT(impl->glSem, 1u, waitBufs.data(), 0u, nullptr, nullptr);

            if (isLeakTracing) {
                impl->resolveLeakTracingBoundaryPixels(ctx, mvp, lightWorld, model);
            } else {
                impl->resolveHybridBoundaryPixels(ctx);
            }
            return;
        }
#endif

        checkCuda(cudaGraphicsMapResources(1, &impl->hybridBufResource, impl->stream),
                  "cudaGraphicsMapResources(hybrid)");
        try {
            void *devPtr = nullptr;
            size_t mappedSize = 0uz;
            checkCuda(cudaGraphicsResourceGetMappedPointer(&devPtr, &mappedSize, impl->hybridBufResource),
                      "cudaGraphicsResourceGetMappedPointer(hybrid)");
            impl->updateGas();
            impl->launchHybridOptix(devPtr, gridSize);
        } catch (...) {
            cudaGraphicsUnmapResources(1, &impl->hybridBufResource, impl->stream);
            throw;
        }
        checkCuda(cudaGraphicsUnmapResources(1, &impl->hybridBufResource, impl->stream),
                  "cudaGraphicsUnmapResources(hybrid)");

        if (isLeakTracing) {
            impl->resolveLeakTracingBoundaryPixels(ctx, mvp, lightWorld, model);
        } else {
            impl->resolveHybridBoundaryPixels(ctx);
        }
        return;
    }

#ifdef _WIN32
    if (impl->useExternalInterop) {
        if (impl->fenceValue > 0u) {
            cudaExternalSemaphoreWaitParams waitParams{};
            waitParams.params.fence.value = impl->fenceValue;
            checkCuda(cudaWaitExternalSemaphoresAsync(&impl->cudaExtSem, &waitParams, 1u, impl->stream),
                      "cudaWaitExternalSemaphoresAsync(pure RT)");
        }

        impl->updateGas();
        impl->launchPureRtOptix(ctx, impl->outputSurface);

        ++impl->fenceValue;
        cudaExternalSemaphoreSignalParams signalParams{};
        signalParams.params.fence.value = impl->fenceValue;
        checkCuda(cudaSignalExternalSemaphoresAsync(&impl->cudaExtSem, &signalParams, 1u, impl->stream),
                  "cudaSignalExternalSemaphoresAsync(pure RT)");

        glSemaphoreParameterui64vEXT(impl->glSem, GL_D3D12_FENCE_VALUE_EXT, &impl->fenceValue);
        const std::array<GLuint, 1> waitTexs{impl->outputTex};
        const std::array<GLenum, 1> waitLayouts{GL_LAYOUT_GENERAL_EXT};
        glWaitSemaphoreEXT(impl->glSem, 0u, nullptr, 1u, waitTexs.data(), waitLayouts.data());

        glBlitNamedFramebuffer(impl->blitFbo, ctx.outputFBO, 0, 0, ctx.windowWidth, ctx.windowHeight, 0, 0,
                               ctx.windowWidth, ctx.windowHeight, GL_COLOR_BUFFER_BIT, GL_NEAREST);

        ++impl->fenceValue;
        glSemaphoreParameterui64vEXT(impl->glSem, GL_D3D12_FENCE_VALUE_EXT, &impl->fenceValue);
        const std::array<GLuint, 1> doneTexs{impl->outputTex};
        const std::array<GLenum, 1> doneLayouts{GL_LAYOUT_GENERAL_EXT};
        glSignalSemaphoreEXT(impl->glSem, 0u, nullptr, 1u, doneTexs.data(), doneLayouts.data());
        glFlush();
        return;
    }
#endif

    checkCuda(cudaGraphicsMapResources(1, &impl->outputImageResource, impl->stream),
              "cudaGraphicsMapResources(pure RT)");

    cudaSurfaceObject_t tempOutputSurf = 0;
    try {
        cudaArray_t mappedOutputArray = nullptr;
        checkCuda(cudaGraphicsSubResourceGetMappedArray(&mappedOutputArray, impl->outputImageResource, 0u, 0u),
                  "cudaGraphicsSubResourceGetMappedArray(output)");

        cudaResourceDesc outResDesc{};
        outResDesc.resType = cudaResourceTypeArray;
        outResDesc.res.array.array = mappedOutputArray;
        checkCuda(cudaCreateSurfaceObject(&tempOutputSurf, &outResDesc), "cudaCreateSurfaceObject(output)");

        impl->updateGas();
        impl->launchPureRtOptix(ctx, tempOutputSurf);
        checkCuda(cudaStreamSynchronize(impl->stream), "cudaStreamSynchronize(fallback interop)");
    } catch (...) {
        cudaStreamSynchronize(impl->stream);
        destroySurfObject(tempOutputSurf);
        cudaGraphicsUnmapResources(1, &impl->outputImageResource, impl->stream);
        throw;
    }

    destroySurfObject(tempOutputSurf);
    checkCuda(cudaGraphicsUnmapResources(1, &impl->outputImageResource, impl->stream),
              "cudaGraphicsUnmapResources(pure RT)");

    if (!impl->writingDirectToOutputFbo) {
        glBlitNamedFramebuffer(impl->blitFbo, ctx.outputFBO, 0, 0, ctx.windowWidth, ctx.windowHeight, 0, 0,
                               ctx.windowWidth, ctx.windowHeight, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    }
}

double RayTracingRenderer::readLastPreprocessMs() const noexcept {
    if (!impl || !impl->gasUpdateRecorded || impl->gasStartEvent == nullptr || impl->gasEndEvent == nullptr) {
        return 0.0;
    }
    impl->gasUpdateRecorded = false;
    if (cudaEventSynchronize(impl->gasEndEvent) != cudaSuccess) {
        return 0.0;
    }
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, impl->gasStartEvent, impl->gasEndEvent) != cudaSuccess) {
        return 0.0;
    }
    return static_cast<double>(ms);
}

void RayTracingRenderer::cleanup() {
    if (impl) {
        impl->cleanup();
    }
}

#else

struct RayTracingRenderer::Impl {};

RayTracingRenderer::RayTracingRenderer() = default;
RayTracingRenderer::~RayTracingRenderer() = default;
RayTracingRenderer::RayTracingRenderer(RayTracingRenderer &&) noexcept = default;
RayTracingRenderer &RayTracingRenderer::operator=(RayTracingRenderer &&) noexcept = default;

bool RayTracingRenderer::isSupported() noexcept {
    return false;
}

void RayTracingRenderer::ensureInitialized([[maybe_unused]] AppContext &ctx) {
    throw std::runtime_error("OptiX ray tracing is not enabled in this build.");
}

void RayTracingRenderer::selectTechnique(AppContext &ctx, TechniqueId technique) {
    ctx.resetAllShadowParams(technique);
    ctx.shadowParams.shadowIntensity = ctx.shadowIntensity;
}

void RayTracingRenderer::render([[maybe_unused]] AppContext &ctx) {
    throw std::runtime_error("OptiX ray tracing is not enabled in this build.");
}

double RayTracingRenderer::readLastPreprocessMs() const noexcept {
    return 0.0;
}

void RayTracingRenderer::cleanup() {}

#endif
