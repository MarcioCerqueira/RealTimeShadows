#include "RayTracingRenderer.h"

#include <algorithm>
#include <array>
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
    const std::filesystem::path local = std::filesystem::path("optixir") / fileName;
    return local;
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

void freeCudaArray(cudaArray_t &arr) noexcept {
    if (arr != nullptr) {
        cudaFreeArray(std::exchange(arr, nullptr));
    }
}

} // namespace

struct RayTracingRenderer::Impl {
    bool initialized = false;
    int registeredWidth = 0;
    int registeredHeight = 0;
    float rayBias = 1e-4f;
    std::uint32_t useTextureForColoring = 0u;
    std::uint32_t useMeshColor = 0u;
    std::uint32_t numTextures = 0u;

    cudaStream_t stream = nullptr;
    OptixDeviceContext optixContext = nullptr;
    OptixModule optixModule = nullptr;
    OptixProgramGroup raygenPG = nullptr;
    OptixProgramGroup missPG = nullptr;
    OptixProgramGroup hitgroupPG = nullptr;
    OptixPipeline pipeline = nullptr;

    DeviceBuffer raygenRecordBuf;
    DeviceBuffer missRecordBuf;
    DeviceBuffer hitgroupRecordBuf;
    OptixShaderBindingTable sbt{};

    DeviceBuffer vertexBuf;
    DeviceBuffer normalBuf;
    DeviceBuffer texcoordBuf;
    DeviceBuffer colorBuf;
    DeviceBuffer indexBuf;

    DeviceBuffer gasOutputBuffer;
    OptixTraversableHandle gasHandle = 0;

    std::array<cudaArray_t, kMaxSceneTextures> sceneTexArrays{};
    std::array<cudaTextureObject_t, kMaxSceneTextures> sceneTexObjects{};

    DeviceBuffer launchParamsBuf;

    GLuint outputPbo = 0u;
    GLuint outputTex = 0u;
    GLuint blitFbo = 0u;
    cudaGraphicsResource_t pboResource = nullptr;

    void initCudaAndOptix() {
        unsigned int glDevCount = 0u;
        int glDevice = 0;
        const cudaError_t glDevErr = cudaGLGetDevices(&glDevCount, &glDevice, 1u, cudaGLDeviceListAll);
        if (glDevErr == cudaSuccess && glDevCount > 0u) {
            checkCuda(cudaSetDevice(glDevice), "cudaSetDevice(GL device)");
        } else {
            checkCuda(cudaSetDevice(0), "cudaSetDevice(0)");
        }

        // Force CUDA runtime context creation on the selected GPU before OptiX init.
        checkCuda(cudaFree(nullptr), "cudaFree(nullptr)");
        checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");

        checkOptix(optixInit(), "optixInit");

        OptixDeviceContextOptions ctxOptions{};
        ctxOptions.logCallbackFunction = &optixLogCallback;
        ctxOptions.logCallbackLevel = 2;
        checkOptix(optixDeviceContextCreate(nullptr, &ctxOptions, &optixContext), "optixDeviceContextCreate");

#ifdef RTS_OPTIX_CACHE_DIR
        std::error_code ec;
        std::filesystem::create_directories(RTS_OPTIX_CACHE_DIR, ec);
        if (ec || optixDeviceContextSetCacheLocation(optixContext, RTS_OPTIX_CACHE_DIR) != OPTIX_SUCCESS) {
            optixDeviceContextSetCacheEnabled(optixContext, 0);
        }
#endif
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

        const std::array<OptixProgramGroup, 3> programGroups{raygenPG, missPG, hitgroupPG};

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
        EmptySbtRecord missRecord{};
        EmptySbtRecord hitgroupRecord{};
        checkOptix(optixSbtRecordPackHeader(raygenPG, &raygenRecord), "optixSbtRecordPackHeader(raygen)");
        checkOptix(optixSbtRecordPackHeader(missPG, &missRecord), "optixSbtRecordPackHeader(miss)");
        checkOptix(optixSbtRecordPackHeader(hitgroupPG, &hitgroupRecord), "optixSbtRecordPackHeader(hitgroup)");

        raygenRecordBuf.upload(&raygenRecord, sizeof(raygenRecord));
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
        const size_t numTriangles = srcIndices.size() / 3uz;

        if (numVertices < 3uz || numTriangles == 0uz) {
            throw std::runtime_error("OptiX GAS build failed: scene mesh has insufficient geometry.");
        }

        std::vector<std::uint32_t> indices;
        indices.reserve(numTriangles * 3uz);
        for (size_t i = 0uz; i < numTriangles * 3uz; ++i) {
            if (srcIndices[i] < 0) {
                throw std::runtime_error("OptiX GAS build failed: negative triangle index encountered.");
            }
            indices.push_back(static_cast<std::uint32_t>(srcIndices[i]));
        }

        auto uploadPaddedVec3 = [&](DeviceBuffer &buf, const std::vector<float> &src) {
            if (src.empty()) {
                return;
            }
            const size_t required = numVertices * 3uz;
            if (src.size() >= required) {
                buf.upload(src.data(), required * sizeof(float));
            } else {
                std::vector<float> padded(required, 0.0f);
                std::ranges::copy(src, padded.begin());
                buf.upload(padded.data(), padded.size() * sizeof(float));
            }
        };

        vertexBuf.upload(pointCloud.data(), numVertices * 3uz * sizeof(float));
        uploadPaddedVec3(normalBuf, normals);
        uploadPaddedVec3(texcoordBuf, texcoords);
        uploadPaddedVec3(colorBuf, colors);
        indexBuf.upload(indices.data(), indices.size() * sizeof(std::uint32_t));

        uploadSceneTextures(*ctx.scene);

        const CUdeviceptr vertexPtr = vertexBuf.devicePtr();
        const std::array<unsigned int, 1> triangleFlags{OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT};

        OptixBuildInput buildInput{};
        buildInput.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        buildInput.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        buildInput.triangleArray.vertexStrideInBytes = 3u * sizeof(float);
        buildInput.triangleArray.numVertices = static_cast<unsigned int>(numVertices);
        buildInput.triangleArray.vertexBuffers = &vertexPtr;
        buildInput.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        buildInput.triangleArray.indexStrideInBytes = 3u * sizeof(std::uint32_t);
        buildInput.triangleArray.numIndexTriplets = static_cast<unsigned int>(numTriangles);
        buildInput.triangleArray.indexBuffer = indexBuf.devicePtr();
        buildInput.triangleArray.flags = triangleFlags.data();
        buildInput.triangleArray.numSbtRecords = 1u;

        OptixAccelBuildOptions accelOptions{};
        accelOptions.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        accelOptions.operation = OPTIX_BUILD_OPERATION_BUILD;

        OptixAccelBufferSizes gasBufferSizes{};
        checkOptix(optixAccelComputeMemoryUsage(optixContext, &accelOptions, &buildInput, 1u, &gasBufferSizes),
                   "optixAccelComputeMemoryUsage");

        DeviceBuffer tempBuf;
        tempBuf.allocate(gasBufferSizes.tempSizeInBytes);
        DeviceBuffer uncompactedBuf;
        uncompactedBuf.allocate(gasBufferSizes.outputSizeInBytes);
        DeviceBuffer compactedSizeBuf;
        compactedSizeBuf.allocate(sizeof(std::uint64_t));

        OptixAccelEmitDesc emitDesc{};
        emitDesc.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
        emitDesc.result = compactedSizeBuf.devicePtr();

        OptixTraversableHandle uncompactedHandle = 0;
        checkOptix(optixAccelBuild(optixContext, stream, &accelOptions, &buildInput, 1u, tempBuf.devicePtr(),
                                   tempBuf.sizeBytes, uncompactedBuf.devicePtr(), uncompactedBuf.sizeBytes,
                                   &uncompactedHandle, &emitDesc, 1u),
                   "optixAccelBuild");
        checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(GAS build)");

        std::uint64_t compactedSize = 0u;
        checkCuda(cudaMemcpy(&compactedSize, compactedSizeBuf.ptr, sizeof(compactedSize), cudaMemcpyDeviceToHost),
                  "cudaMemcpy(compacted size)");

        if (compactedSize > 0u && compactedSize < gasBufferSizes.outputSizeInBytes) {
            gasOutputBuffer.allocate(static_cast<size_t>(compactedSize));
            checkOptix(optixAccelCompact(optixContext, stream, uncompactedHandle, gasOutputBuffer.devicePtr(),
                                         gasOutputBuffer.sizeBytes, &gasHandle),
                       "optixAccelCompact");
            checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(GAS compact)");
        } else {
            gasOutputBuffer = std::move(uncompactedBuf);
            gasHandle = uncompactedHandle;
        }

        const float sceneExtent = glm::length(ctx.sceneMaxBounds - ctx.sceneMinBounds);
        rayBias = std::max(1e-4f, sceneExtent * 2e-5f);
    }

    void destroyInterop() noexcept {
        unregisterCudaResource(pboResource);
        if (blitFbo != 0u) {
            glDeleteFramebuffers(1, &blitFbo);
            blitFbo = 0u;
        }
        if (outputTex != 0u) {
            glDeleteTextures(1, &outputTex);
            outputTex = 0u;
        }
        if (outputPbo != 0u) {
            glDeleteBuffers(1, &outputPbo);
            outputPbo = 0u;
        }
        registeredWidth = 0;
        registeredHeight = 0;
    }

    void ensureInteropRegistered(const AppContext &ctx) {
        if (pboResource != nullptr && registeredWidth == ctx.windowWidth && registeredHeight == ctx.windowHeight) {
            return;
        }

        if (stream != nullptr) {
            cudaStreamSynchronize(stream);
        }
        destroyInterop();

        const size_t pboBytes = static_cast<size_t>(ctx.windowWidth) * static_cast<size_t>(ctx.windowHeight) * 4uz;
        glCreateBuffers(1, &outputPbo);
        glNamedBufferData(outputPbo, static_cast<GLsizeiptr>(pboBytes), nullptr, GL_STREAM_DRAW);

        glCreateTextures(GL_TEXTURE_2D, 1, &outputTex);
        glTextureStorage2D(outputTex, 1, GL_RGBA8, ctx.windowWidth, ctx.windowHeight);
        glTextureParameteri(outputTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTextureParameteri(outputTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

        glCreateFramebuffers(1, &blitFbo);
        glNamedFramebufferTexture(blitFbo, GL_COLOR_ATTACHMENT0, outputTex, 0);
        glNamedFramebufferReadBuffer(blitFbo, GL_COLOR_ATTACHMENT0);

        checkCuda(cudaGraphicsGLRegisterBuffer(&pboResource, outputPbo, cudaGraphicsRegisterFlagsWriteDiscard),
                  "cudaGraphicsGLRegisterBuffer(outputPbo)");

        registeredWidth = ctx.windowWidth;
        registeredHeight = ctx.windowHeight;
    }

    void cleanup() noexcept {
        if (stream != nullptr) {
            cudaStreamSynchronize(stream);
        }

        destroyInterop();

        for (size_t i = 0uz; i < kMaxSceneTextures; ++i) {
            destroyTexObject(sceneTexObjects[i]);
            freeCudaArray(sceneTexArrays[i]);
        }
        numTextures = 0u;

        launchParamsBuf.reset();
        gasOutputBuffer.reset();
        gasHandle = 0;

        indexBuf.reset();
        colorBuf.reset();
        texcoordBuf.reset();
        normalBuf.reset();
        vertexBuf.reset();

        raygenRecordBuf.reset();
        missRecordBuf.reset();
        hitgroupRecordBuf.reset();
        sbt = {};

        if (pipeline != nullptr) {
            optixPipelineDestroy(std::exchange(pipeline, nullptr));
        }
        if (hitgroupPG != nullptr) {
            optixProgramGroupDestroy(std::exchange(hitgroupPG, nullptr));
        }
        if (missPG != nullptr) {
            optixProgramGroupDestroy(std::exchange(missPG, nullptr));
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
        if (stream != nullptr) {
            cudaStreamDestroy(std::exchange(stream, nullptr));
        }

        initialized = false;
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
    if (!impl->initialized) {
        try {
            impl->initCudaAndOptix();
            impl->buildPipeline();
            impl->buildGas(ctx);
            impl->launchParamsBuf.allocate(sizeof(RayTracingLaunchParams));
            impl->ensureInteropRegistered(ctx);
            impl->initialized = true;
        } catch (...) {
            impl->cleanup();
            throw;
        }
    } else {
        impl->ensureInteropRegistered(ctx);
    }
}

void RayTracingRenderer::selectTechnique(AppContext &ctx, TechniqueId technique) {
    ctx.resetAllShadowParams(technique);
    ctx.shadowParams.shadowIntensity = ctx.shadowIntensity;
}

void RayTracingRenderer::render(AppContext &ctx) {
    ensureInitialized(ctx);

    const glm::vec3 lightWorld = ctx.computeLightPosition();
    const glm::mat4 proj = ctx.cameraProjectionMatrix();
    const glm::mat4 view = ctx.cameraViewMatrix();
    const glm::mat4 model = ctx.applySceneTransform(glm::mat4(1.0f));
    const glm::mat4 mv = view * model;
    const glm::mat4 invMvp = glm::inverse(proj * mv);
    const glm::mat3 normalMatrix = glm::inverseTranspose(glm::mat3(mv));
    const glm::vec3 lightObj = glm::vec3(glm::inverse(model) * glm::vec4(lightWorld, 1.0f));
    const glm::vec3 lightEye = worldToEyeLightPos(view, lightWorld);

    checkCuda(cudaGraphicsMapResources(1, &impl->pboResource, impl->stream), "cudaGraphicsMapResources");

    try {
        void *devPtr = nullptr;
        size_t mappedSize = 0uz;
        checkCuda(cudaGraphicsResourceGetMappedPointer(&devPtr, &mappedSize, impl->pboResource),
                  "cudaGraphicsResourceGetMappedPointer");

        RayTracingLaunchParams launchParams{};
        launchParams.traversable = impl->gasHandle;
        launchParams.outputPixels = static_cast<uchar4 *>(devPtr);
        launchParams.vertices = static_cast<const float3 *>(impl->vertexBuf.ptr);
        launchParams.normals = static_cast<const float3 *>(impl->normalBuf.ptr);
        launchParams.texcoords = static_cast<const float3 *>(impl->texcoordBuf.ptr);
        launchParams.colors = static_cast<const float3 *>(impl->colorBuf.ptr);
        launchParams.indices = static_cast<const uint3 *>(impl->indexBuf.ptr);
        for (size_t i = 0uz; i < kMaxSceneTextures; ++i) {
            launchParams.textures[i] = impl->sceneTexObjects[i];
        }
        std::memcpy(launchParams.invMvp, glm::value_ptr(invMvp), sizeof(launchParams.invMvp));
        std::memcpy(launchParams.mv, glm::value_ptr(mv), sizeof(launchParams.mv));
        std::memcpy(launchParams.normalMatrix, glm::value_ptr(normalMatrix), sizeof(launchParams.normalMatrix));
        launchParams.lightPosObj = make_float3(lightObj.x, lightObj.y, lightObj.z);
        launchParams.lightPosEye = make_float3(lightEye.x, lightEye.y, lightEye.z);
        launchParams.shadowIntensity = ctx.shadowIntensity;
        launchParams.rayBias = impl->rayBias;
        launchParams.width = static_cast<std::uint32_t>(ctx.windowWidth);
        launchParams.height = static_cast<std::uint32_t>(ctx.windowHeight);
        launchParams.useTextureForColoring = impl->useTextureForColoring;
        launchParams.useMeshColor = impl->useMeshColor;
        launchParams.numTextures = impl->numTextures;

        checkCuda(cudaMemcpyAsync(impl->launchParamsBuf.ptr, &launchParams, sizeof(launchParams),
                                  cudaMemcpyHostToDevice, impl->stream),
                  "cudaMemcpyAsync(launchParams)");

        checkOptix(optixLaunch(impl->pipeline, impl->stream, impl->launchParamsBuf.devicePtr(), sizeof(launchParams),
                               &impl->sbt, static_cast<unsigned int>(ctx.windowWidth),
                               static_cast<unsigned int>(ctx.windowHeight), 1u),
                   "optixLaunch");
    } catch (...) {
        cudaGraphicsUnmapResources(1, &impl->pboResource, impl->stream);
        throw;
    }

    checkCuda(cudaGraphicsUnmapResources(1, &impl->pboResource, impl->stream), "cudaGraphicsUnmapResources");

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, impl->outputPbo);
    glTextureSubImage2D(impl->outputTex, 0, 0, 0, ctx.windowWidth, ctx.windowHeight, GL_RGBA, GL_UNSIGNED_BYTE,
                        nullptr);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    glBlitNamedFramebuffer(impl->blitFbo, ctx.outputFBO, 0, 0, ctx.windowWidth, ctx.windowHeight, 0, 0, ctx.windowWidth,
                           ctx.windowHeight, GL_COLOR_BUFFER_BIT, GL_NEAREST);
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

void RayTracingRenderer::cleanup() {}

#endif
