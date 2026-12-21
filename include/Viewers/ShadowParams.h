#ifndef SHADOWPARAMS_H
#define SHADOWPARAMS_H

#include <array>
#include <GL/glew.h>
#include "glm/glm.hpp"

struct ShadowParams {
    static constexpr int kMaxLightSamples = 1024;
    static constexpr int kQuadTreeCorners = 4;

    glm::mat4 lightMVP{1.0f};
    glm::mat4 lightMV{1.0f};
    glm::mat4 lightP{1.0f};
    std::array<glm::mat4, kMaxLightSamples> lightMVPs{};
    std::array<int, kQuadTreeCorners> localQuadTreeHash = {};
    std::array<float, kMaxLightSamples> accFactor = {}; // adaptiveSampling

    int shadowMapWidth = 0;
    int shadowMapHeight = 0;
    int windowWidth = 0;
    int windowHeight = 0;
    int maxSearch = 0; // SMSR / RBSSM
    int kernelOrder = 0;
    int penumbraSize = 0;
    int blockerSearchSize = 0;
    int kernelSize = 0;
    int lightSourceRadius = 0;
    int numberOfSamples = 0; // monteCarlo
    int currentShadowMapSample = 0;
    int quadTreeLevel = 0;

    float shadowIntensity = 0.0f;
    float blockerThreshold = 0.0f; // SSSM
    float filterThreshold = 0.0f;  // SSSM
    float depthThreshold = 0.0f;   // SMSR / RBSSM
    float HSMAlpha = 0.0f;
    float HSMBeta = 0.0f;

    // Hard shadow mapping flags
    bool tricubicPCF = false;
    bool bilinearPCF = false;
    bool VSM = false;
    bool ESM = false;
    bool EVSM = false;
    bool MSM = false; // Hamburger
    bool naive = false;
    bool SMSR = false;
    bool RPCFPlusSMSR = false;  // SMSR
    bool RSMSS = false;         // SMSR
    bool RPCFPlusRSMSS = false; // SMSR
    bool EDTSM = false;
    bool conservative = false;

    // Soft shadow mapping flags
    bool renderFromCamera = false;
    bool renderFromGBuffer = false;
    bool monteCarlo = false;
    bool adaptiveSampling = false;
    bool adaptiveSamplingLowerAccuracy = false;
    bool revectorizationBasedAdaptiveSampling = false;
    bool quadTreeEvaluation = false;
    bool revectorizationBasedQuadTreeEvaluation = false;
    bool RPCF = false;
    bool PCSS = false;
    bool SAVSM = false;
    bool VSSM = false;
    bool ESSM = false;
    bool MSSM = false;
    bool RBSSM = false;
    bool EDTSSM = false;
    bool SSPCSS = false;
    bool SSABSS = false;
    bool SSSM = false;
    bool SSRBSSM = false;
    bool SSEDTSSM = false;
    bool SAT = false;

    // Texture usage flags and handles
    bool useHardShadowMap = false;
    bool useSoftShadowMap = false;
    bool usePartialAverageBlockerDepthMap = false;
    bool useHierarchicalShadowMap = false;

    GLuint shadowMap = 0;
    GLuint shadowMapArray = 0;
    GLuint discontinuityMapArray = 0;
    GLuint SATShadowMap = 0;
    GLuint hierarchicalShadowMap = 0;
    GLuint hardShadowMap = 0;
    GLuint softShadowMap = 0;
    GLuint partialAverageBlockerDepthMap = 0;
    GLuint vertexMap = 0;
    GLuint normalMap = 0;
    GLuint colorMap = 0;
    GLuint visibilityMap = 0;
};

#endif
