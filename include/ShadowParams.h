#ifndef SHADOWPARAMS_H
#define SHADOWPARAMS_H

#include <array>
#include <cstdint>
#include <GL/glew.h>
#include <glm/glm.hpp>

enum class ShadowCategory : std::uint8_t {
    ShadowVolumes,
    HardShadowMapping,
    FilteredHardShadow,
    SoftShadowMapping,
    RayTracing
};

enum class TechniqueId : std::uint8_t {
    // Ray Tracing (OptiX Reference & Hybrid Raster + RT)
    RayTracing,
    HybridRayTracing,
    LeakTracing,
    // Shadow Volumes
    ShadowVolumes,
    CCShadowVolumes,
    PerTriangleHSV,
    ZPPlus,
    // Hard Shadow Mapping
    TraditionalSM,
    BilinearPCF,
    TricubicPCF,
    VSM,
    ESM,
    EVSM,
    MSM,
    ConservativeSMSR,
    NonConservativeSMSR,
    ShadowSilhouetteMaps,
    AliasFreeShadowMaps,
    RGSM,
    SPSM,
    RSMSS,
    RPCFPlusSMSR,
    RPCFPlusRSMSS,
    EDTSM,
    // Soft Shadow Mapping
    PCSS,
    SAVSM,
    VSSM,
    ESSM,
    MSSM,
    RBSSM,
    EDTSSM,
    SSPCSS,
    SSABSS,
    SSSM,
    SSRBSSM,
    SSEDTSSM,
    MonteCarlo,
    AdaptiveSampling,
    RBAdaptiveSampling
};

struct ShadowParams {
    static constexpr int kMaxLightSamples = 1024;
    static constexpr int kQuadTreeCorners = 4;

    TechniqueId technique = TechniqueId::TraditionalSM;

    glm::mat4 lightMVP{1.0f};
    glm::mat4 lightMV{1.0f};
    glm::mat4 lightP{1.0f};
    std::array<glm::mat4, kMaxLightSamples> lightMVPs{};
    std::array<int, kQuadTreeCorners> localQuadTreeHash = {};
    std::array<float, kMaxLightSamples> accFactor = {};

    int shadowMapWidth = 0;
    int shadowMapHeight = 0;
    int windowWidth = 0;
    int windowHeight = 0;
    int maxSearch = 0;
    int kernelOrder = 0;
    int penumbraSize = 0;
    int blockerSearchSize = 0;
    int kernelSize = 0;
    int lightSourceRadius = 0;
    int numberOfSamples = 0;
    int currentShadowMapSample = 0;
    int quadTreeLevel = 0;

    float shadowIntensity = 0.0f;
    float blockerThreshold = 0.0f;
    float filterThreshold = 0.0f;
    float depthThreshold = 0.0f;
    float HSMAlpha = 0.0f;
    float HSMBeta = 0.0f;
    float lightDepthMin = 1.0f;
    float lightDepthMax = 1000.0f;

    // Dynamic pass/toggle state
    bool useSAT = false;
    bool adaptiveSamplingLowerAccuracy = false;
    bool useRPCF = false;
    bool quadTreeEvaluation = false;
    bool revectorizationQuadTreeEvaluation = false;
    bool renderFromCamera = false;
    bool renderFromGBuffer = false;
    bool useHardShadowMap = false;
    bool useSoftShadowMap = false;
    bool usePartialAverageBlockerDepthMap = false;
    bool useHierarchicalShadowMap = false;

    // Bound texture handles
    GLuint shadowMap = 0;
    GLuint shadowMapDepth = 0;
    GLuint shadowMapArray = 0;
    GLuint discontinuityMapArray = 0;
    GLuint SATShadowMap = 0;
    GLuint hierarchicalShadowMap = 0;
    GLuint hardShadowMap = 0;
    GLuint softShadowMap = 0;
    GLuint vertexMap = 0;
    GLuint normalMap = 0;
    GLuint colorMap = 0;
    GLuint visibilityMap = 0;

    [[nodiscard]] bool isScreenSpace() const noexcept {
        using enum TechniqueId;
        return technique == SSPCSS || technique == SSABSS || technique == SSSM || technique == SSRBSSM ||
               technique == SSEDTSSM;
    }

    [[nodiscard]] bool isHardMomentOrExp() const noexcept {
        using enum TechniqueId;
        return technique == VSM || technique == ESM || technique == EVSM || technique == MSM;
    }

    [[nodiscard]] bool isSoftMomentOrExp() const noexcept {
        using enum TechniqueId;
        return technique == SAVSM || technique == VSSM || technique == ESSM || technique == MSSM;
    }

    [[nodiscard]] bool isHardRevectorized() const noexcept {
        using enum TechniqueId;
        return technique == ConservativeSMSR || technique == NonConservativeSMSR || technique == RSMSS ||
               technique == RPCFPlusSMSR || technique == RPCFPlusRSMSS || technique == EDTSM;
    }

    [[nodiscard]] bool isAdaptiveSampling() const noexcept {
        using enum TechniqueId;
        return technique == AdaptiveSampling || technique == RBAdaptiveSampling;
    }

    void resetForTechnique(TechniqueId id) noexcept {
        *this = ShadowParams{};
        technique = id;
    }
};

#endif
