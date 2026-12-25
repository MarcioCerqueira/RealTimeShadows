#include "AppContext.h"

#include <algorithm>
#include <array>
#include <print>
#include <ranges>
#include <utility>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace {

glm::mat4 makeMSMQuantizationMatrix() noexcept {
    glm::mat4 m;
    m[0][0] = -2.07224649f;
    m[0][1] = 32.2370378f;
    m[0][2] = -68.5710746f;
    m[0][3] = 39.3703274f;
    m[1][0] = 13.7948857f;
    m[1][1] = -59.4683976f;
    m[1][2] = 82.035975f;
    m[1][3] = -35.3649032f;
    m[2][0] = 0.105877704f;
    m[2][1] = -1.90774663f;
    m[2][2] = 9.34965551f;
    m[2][3] = -6.65434907f;
    m[3][0] = 9.79240621f;
    m[3][1] = -33.76521106f;
    m[3][2] = 47.9456097f;
    m[3][3] = -23.9728048f;
    return glm::transpose(m);
}

constexpr glm::vec4 kMSMTQuantization{0.0359558848f, 0.0f, 0.0f, 0.0f};

} // namespace

glm::vec4 msmFarPlaneClearValue() noexcept {
    return makeMSMQuantizationMatrix() * glm::vec4(1.0f) + kMSMTQuantization;
}

glm::mat4 makeBiasMatrix() noexcept {
    glm::mat4 bias(0.0f);
    bias[0][0] = 0.5f;
    bias[1][1] = 0.5f;
    bias[2][2] = 0.5f;
    bias[3][0] = 0.5f;
    bias[3][1] = 0.5f;
    bias[3][2] = 0.5f;
    bias[3][3] = 1.0f;
    return bias;
}

void AppContext::initCommonResources(const std::filesystem::path &configurationFile) {
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    scene = std::make_unique<Mesh>();
    sceneLoader = std::make_unique<SceneLoader>(configurationFile, *scene);
    sceneLoader->load();
    std::println("{} triangles", scene->getNumberOfTriangles());

    cameraEye = sceneLoader->getCameraPosition();
    cameraAt = sceneLoader->getCameraAt();
    cameraUp = glm::vec3(0.0f, 0.0f, 1.0f);
    lightAt = sceneLoader->getLightAt();
    lightUp = glm::vec3(0.0f, 0.0f, 1.0f);

    fullscreenQuad.init();
    sceneBuffers.upload(*scene, GL_STATIC_DRAW);
    pcfSampler.createShadowPCF();
    shadowCompareNearestSampler.createShadowNearest();

    recomputeSceneBounds();

    sceneTextures.clear();
    if (scene->textureFromImage()) {
        const auto &images = scene->getTextures();
        sceneTextures.reserve(images.size());
        for (const auto &image : images) {
            Texture2D tex;
            tex.createRGB8(image.width, image.height, image.pixels.data());
            sceneTextures.push_back(std::move(tex));
        }
    }

    gBufferVertexTex.createRGBA32F(windowWidth, windowHeight, GL_NEAREST);
    gBufferNormalTex.createRGBA16F(windowWidth, windowHeight, GL_NEAREST);
    gBufferColorTex.createRGBA8(windowWidth, windowHeight, GL_NEAREST);
    gBufferDepthTex.createDepth32F(windowWidth, windowHeight);
    gBufferFBO.create(gBufferDepthTex.id(), {gBufferVertexTex.id(), gBufferNormalTex.id(), gBufferColorTex.id()});

    shadowParams.vertexMap = gBufferVertexTex.id();
    shadowParams.normalMap = gBufferNormalTex.id();
    shadowParams.colorMap = gBufferColorTex.id();

    commonSceneShader = ShaderProgram::load("Shaders/Common/Scene.vert", "Shaders/Common/Scene.frag");
    commonDepthOnlyShader = ShaderProgram::load("Shaders/Common/DepthOnly.vert", "Shaders/Common/DepthOnly.frag");
    commonGBufferShader = ShaderProgram::load("Shaders/Common/GBuffer.vert", "Shaders/Common/GBuffer.frag");
    commonPhongShadingShader = ShaderProgram::loadFullscreen("Shaders/Common/PhongShading.frag");
}

void AppContext::recomputeSceneBounds() noexcept {
    sceneMinBounds = glm::vec3(0.0f);
    sceneMaxBounds = glm::vec3(0.0f);
    if (!scene) {
        return;
    }
    if (const auto &pts = scene->getPointCloud(); pts.size() >= 3uz) {
        glm::vec3 minB(pts[0], pts[1], pts[2]);
        glm::vec3 maxB = minB;
        for (size_t i = 3uz; i + 2uz < pts.size(); i += 3uz) {
            minB.x = std::min(minB.x, pts[i]);
            minB.y = std::min(minB.y, pts[i + 1uz]);
            minB.z = std::min(minB.z, pts[i + 2uz]);
            maxB.x = std::max(maxB.x, pts[i]);
            maxB.y = std::max(maxB.y, pts[i + 1uz]);
            maxB.z = std::max(maxB.z, pts[i + 2uz]);
        }
        sceneMinBounds = minB;
        sceneMaxBounds = maxB;
    }
}

glm::vec3 AppContext::computeLightPosition() const {
    glm::vec3 lightEye = sceneLoader->getLightPosition() + lightTranslationVector;

    if (animationOn) {
        const glm::mat4 rot =
            glm::rotate(glm::mat4(1.0f), glm::radians(animation / 10.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        lightEye = glm::mat3(rot) * lightEye;
    }

    return lightEye;
}

glm::mat4 AppContext::applySceneTransform(const glm::mat4 &baseModel) const {
    glm::mat4 model = glm::translate(baseModel, translationVector);
    model = glm::rotate(model, glm::radians(rotationAngles[0]), glm::vec3(1.0f, 0.0f, 0.0f));
    model = glm::rotate(model, glm::radians(rotationAngles[1]), glm::vec3(0.0f, 1.0f, 0.0f));
    model = glm::rotate(model, glm::radians(rotationAngles[2]), glm::vec3(0.0f, 0.0f, 1.0f));
    return model;
}

glm::mat4 AppContext::cameraProjectionMatrix() const {
    const float aspect = static_cast<float>(windowWidth) / static_cast<float>(windowHeight);
    return glm::perspective(glm::radians(fov), aspect, zNear, zFar);
}

glm::mat4 AppContext::cameraViewMatrix() const {
    return glm::lookAt(cameraEye, cameraAt, cameraUp);
}

glm::vec2 AppContext::computeLightDepthBounds(const glm::mat4 &lightView, const glm::mat4 &model) const noexcept {
    const glm::mat4 lv = lightView * model;
    const std::array<glm::vec3, 8> corners{{
        {sceneMinBounds.x, sceneMinBounds.y, sceneMinBounds.z},
        {sceneMaxBounds.x, sceneMinBounds.y, sceneMinBounds.z},
        {sceneMinBounds.x, sceneMaxBounds.y, sceneMinBounds.z},
        {sceneMaxBounds.x, sceneMaxBounds.y, sceneMinBounds.z},
        {sceneMinBounds.x, sceneMinBounds.y, sceneMaxBounds.z},
        {sceneMaxBounds.x, sceneMinBounds.y, sceneMaxBounds.z},
        {sceneMinBounds.x, sceneMaxBounds.y, sceneMaxBounds.z},
        {sceneMaxBounds.x, sceneMaxBounds.y, sceneMaxBounds.z},
    }};

    float minZ = 1e30f;
    float maxZ = -1e30f;
    for (const auto &c : corners) {
        const float eyeDist = -(lv * glm::vec4(c, 1.0f)).z;
        minZ = std::min(minZ, eyeDist);
        maxZ = std::max(maxZ, eyeDist);
    }

    const float pad = std::max(2.0f, 0.05f * (maxZ - minZ));
    minZ = std::max(zNear, minZ - pad);
    maxZ = std::min(zFar, std::max(minZ + 1.0f, maxZ + pad));
    return {minZ, maxZ};
}

void AppContext::configureLinearizationUniforms(const ShaderProgram &shader) const {
    shader.setUniform("zNear", zNear);
    shader.setUniform("zFar", zFar);
    shader.setUniform("lightDepthMin", shadowParams.lightDepthMin);
    shader.setUniform("lightDepthMax", shadowParams.lightDepthMax);
    shader.setUniform("fov", fov);
}

void AppContext::configureMomentsUniforms(const ShaderProgram &shader) const {
    using enum TechniqueId;
    const TechniqueId t = shadowParams.technique;
    const bool isVSM = (t == VSM);
    const bool isMSM = (t == MSM);
    const bool isSAVSM = (t == SAVSM);
    const bool isVSSM = (t == VSSM);
    const bool isMSSM = (t == MSSM);

    shader.setUniform("VSM", isVSM);
    shader.setUniform("MSM", isMSM);
    shader.setUniform("SAVSM", isSAVSM);
    shader.setUniform("VSSM", isVSSM);
    shader.setUniform("MSSM", isMSSM);

    if (isMSM || isMSSM) {
        const glm::mat4 mQuantization = makeMSMQuantizationMatrix();
        const glm::mat4 mQuantizationInverse = glm::inverse(mQuantization);
        if (isMSM) {
            shader.setUniform("tQuantization", kMSMTQuantization);
            shader.setUniform("mQuantization", mQuantization);
            shader.setUniform("mQuantizationInverse", mQuantizationInverse);
        } else {
            shader.setUniform("momentTranslationVector", kMSMTQuantization);
            shader.setUniform("momentRotationMatrix", mQuantization);
            shader.setUniform("momentInverseRotationMatrix", mQuantizationInverse);
        }
    }
}

void AppContext::configurePhongUniforms(const ShaderProgram &shader, const glm::mat4 &proj, const glm::mat4 &view,
                                        const glm::mat4 &model, const glm::vec3 &lightPos,
                                        bool updateCameraNormalMatrix) {
    const glm::mat4 mvp = proj * view * model;
    const glm::mat4 mv = view * model;

    if (updateCameraNormalMatrix) {
        cameraNormalMatrix = glm::inverseTranspose(glm::mat3(mv));
        hasCameraNormalMatrix = true;
    }

    const glm::vec3 eyeLightPos = updateCameraNormalMatrix ? worldToEyeLightPos(view, lightPos) : lightPos;

    shader.setUniform("fov", fov);
    shader.setUniform("MVP", mvp);
    if (shader.uniformLocation("inverseMVP") != -1) {
        shader.setUniform("inverseMVP", glm::inverse(mvp));
    }
    shader.setUniform("MV", mv);
    shader.setUniform("normalMatrix", cameraNormalMatrix);
    shader.setUniform("lightPosition", eyeLightPos);
    shader.setUniform("cameraPosition", cameraEye);
}

void AppContext::configureGBufferUniforms(const ShaderProgram &shader, GLuint optionalShadowTex) const {
    shader.bindTexture(8, "vertexMap", gBufferVertexTex.id());
    shader.bindTexture(9, "normalMap", gBufferNormalTex.id());
    shader.bindTexture(10, "colorMap", gBufferColorTex.id());

    if (optionalShadowTex != 0) {
        shader.setUniform("hardShadowMap", 11);
        shader.setUniform("shadowIntensityMap", 11);
        glBindTextureUnit(11, optionalShadowTex);
    }
}

void AppContext::configureShadowUniforms(const ShaderProgram &shader) const {
    using enum TechniqueId;
    const ShadowParams &p = shadowParams;
    const TechniqueId t = p.technique;
    const bool screenSpace = p.isScreenSpace();
    const bool isAdaptive = p.isAdaptiveSampling();
    const bool isRBAdaptive = (t == RBAdaptiveSampling);
    const bool isMonteCarlo = (t == MonteCarlo);
    const bool isSoftMomentOrExp = p.isSoftMomentOrExp();

    const glm::mat4 bias = makeBiasMatrix();
    const glm::mat4 biasedLightMVP = bias * p.lightMVP;

    shader.setUniform("lightMVP", biasedLightMVP);
    shader.setUniform("lightMV", p.lightMV);
    shader.setUniform("lightP", p.lightP);
    if (shader.uniformLocation("lightMVPInv") != -1 || shader.uniformLocation("inverseLightMVP") != -1) {
        const glm::mat4 invLightMVP = glm::inverse(biasedLightMVP);
        shader.setUniform("lightMVPInv", invLightMVP);
        shader.setUniform("inverseLightMVP", invLightMVP);
    }

    if (isAdaptive && p.quadTreeEvaluation) {
        shader.setUniformArray("shadowMapIndices", p.localQuadTreeHash);
        std::array<glm::mat4, ShadowParams::kQuadTreeCorners> quadTreeLightMVPs{};
        for (auto &&[mvp, hashIndex] : std::views::zip(quadTreeLightMVPs, p.localQuadTreeHash)) {
            if (hashIndex >= 0 && hashIndex < ShadowParams::kMaxLightSamples) {
                mvp = bias * p.lightMVPs[static_cast<size_t>(hashIndex)];
            } else {
                mvp = glm::mat4(1.0f);
            }
        }
        shader.setUniformArray("lightMVPs", quadTreeLightMVPs);
    } else if (isMonteCarlo || (isAdaptive && !p.quadTreeEvaluation)) {
        if (const int sampleCount = std::clamp(p.numberOfSamples, 0, ShadowParams::kMaxLightSamples); sampleCount > 0) {
            const auto count = static_cast<size_t>(sampleCount);
            auto lightTrans = std::span{p.lightMVPs}.first(count) | std::views::transform([&](const auto &lightMvp) {
                                  const glm::mat4 sampleMVP = bias * lightMvp;
                                  return glm::vec4(sampleMVP[3][0], sampleMVP[3][1], sampleMVP[3][2], sampleMVP[3][3]);
                              }) |
                              std::ranges::to<std::vector>();
            shader.setUniformArray("lightMVPTrans", lightTrans);
            shader.setUniformArray("lightSampleWeights", std::span{p.accFactor}.first(count));
        }
    }

    shader.setUniform("shadowMapWidth", p.shadowMapWidth);
    shader.setUniform("shadowMapHeight", p.shadowMapHeight);
    shader.setUniform("windowWidth", p.windowWidth);
    shader.setUniform("windowHeight", p.windowHeight);
    shader.setUniform("shadowIntensity", p.shadowIntensity);

    // Hard shadow mapping uniforms
    shader.setUniform("bilinearPCF", t == BilinearPCF);
    shader.setUniform("tricubicPCF", t == TricubicPCF);
    shader.setUniform("ESM", t == ESM);
    shader.setUniform("EVSM", t == EVSM);
    shader.setUniform("naive", t == TraditionalSM);
    shader.setUniform("kernelOrder", p.kernelOrder);
    shader.setUniform("penumbraSize", p.penumbraSize);

    // Soft shadow mapping uniforms
    shader.setUniform("numberOfSamples", p.numberOfSamples);
    shader.setUniform("blockerSearchSize", p.blockerSearchSize - (screenSpace ? 1 : 0));
    shader.setUniform("kernelSize", p.kernelSize);
    shader.setUniform("lightSourceRadius", p.lightSourceRadius);

    if (t == SSSM) {
        shader.setUniform("blockerThreshold", p.blockerThreshold);
        shader.setUniform("filterThreshold", p.filterThreshold);
    } else if (t == RBSSM || t == SSRBSSM || isRBAdaptive || t == EDTSSM || t == SSEDTSSM) {
        shader.setUniform("maxSearch", p.maxSearch);
        shader.setUniform("depthThreshold", p.depthThreshold);
        shader.setUniform("shadowMapStep", glm::vec2(1.0f / static_cast<float>(p.shadowMapWidth),
                                                     1.0f / static_cast<float>(p.shadowMapHeight)));
        shader.setUniform("currentShadowMapSample", p.currentShadowMapSample);
        shader.setUniform("quadTreeLevel", p.quadTreeLevel);
        shader.setUniform("RPCF", p.useRPCF);
    }

    shader.setUniform("SAT", p.useSAT);
    shader.setUniform("monteCarlo", isMonteCarlo);
    shader.setUniform("adaptiveSampling", isAdaptive);
    shader.setUniform("adaptiveSamplingLowerAccuracy", p.adaptiveSamplingLowerAccuracy);
    shader.setUniform("PCSS", t == PCSS);
    shader.setUniform("ESSM", t == ESSM);
    shader.setUniform("SSPCSS", t == SSPCSS);
    shader.setUniform("SSABSS", t == SSABSS);
    shader.setUniform("SSSM", t == SSSM);
    shader.setUniform("SSRBSSM", t == SSRBSSM);
    shader.setUniform("SSEDTSSM", t == SSEDTSSM);

    configureMomentsUniforms(shader);
    shader.bindTexture(0, "shadowMap", p.shadowMap);
    glBindSampler(0, 0);
    if (p.shadowMapDepth != 0) {
        shader.bindTexture(14, "shadowMapCompare", p.shadowMapDepth);
        pcfSampler.bind(14);
    } else {
        glBindSampler(14, 0);
    }

    if (p.renderFromGBuffer) {
        shader.bindTexture(8, "vertexMap", gBufferVertexTex.id());
        shader.bindTexture(9, "normalMap", gBufferNormalTex.id());
        shader.bindTexture(10, "colorMap", gBufferColorTex.id());

        if (p.useSoftShadowMap) {
            shader.setUniform("softShadowMap", 1);
            shader.setUniform("shadowIntensityMap", 1);
            glBindTextureUnit(1, p.softShadowMap);
        } else if (screenSpace && (p.useHardShadowMap || p.usePartialAverageBlockerDepthMap)) {
            shader.bindTexture(1, "hardShadowMap", p.hardShadowMap);
        } else if (isSoftMomentOrExp) {
            shader.bindTexture(1, "SATShadowMap", p.SATShadowMap);
        }
    }

    if (p.useHierarchicalShadowMap) {
        shader.bindTexture(11, "hierarchicalShadowMap", p.hierarchicalShadowMap);
    } else if (isMonteCarlo || isAdaptive) {
        shader.bindTexture(11, "shadowMapArray", p.shadowMapArray);
    }

    if (p.revectorizationQuadTreeEvaluation) {
        shader.setUniform("discontinuityMapArray", 12);
        shader.setUniform("visibilityMap", 13);
    }
    if (isRBAdaptive) {
        glBindTextureUnit(12, p.discontinuityMapArray);
        glBindTextureUnit(13, p.visibilityMap);
    }

    configureLinearizationUniforms(shader);
}

void AppContext::configureRevectorizationUniforms(const ShaderProgram &shader) const {
    using enum TechniqueId;
    const ShadowParams &p = shadowParams;
    const TechniqueId t = p.technique;

    const glm::mat4 biasedLightMVP = makeBiasMatrix() * p.lightMVP;
    const glm::mat4 inverseMVP = glm::inverse(biasedLightMVP);

    shader.setUniform("width", windowWidth);
    shader.setUniform("height", windowHeight);
    shader.setUniform("shadowMapWidth", p.shadowMapWidth);
    shader.setUniform("shadowMapHeight", p.shadowMapHeight);
    shader.setUniform("shadowMapStep", glm::vec2(1.0f / static_cast<float>(p.shadowMapWidth),
                                                 1.0f / static_cast<float>(p.shadowMapHeight)));
    shader.setUniform("maxSearch", p.maxSearch);
    shader.setUniform("depthThreshold", p.depthThreshold);
    shader.setUniform("shadowIntensity", p.shadowIntensity);
    shader.setUniform("lightMVP", biasedLightMVP);
    shader.setUniform("inverseLightMVP", inverseMVP);
    shader.setUniform("kernelOrder", p.kernelOrder);
    shader.setUniform("penumbraSize", p.penumbraSize);

    shader.setUniform("RSMSS", t == RSMSS);
    shader.setUniform("SMSR", t == ConservativeSMSR || t == NonConservativeSMSR);
    shader.setUniform("RPCFPlusSMSR", t == RPCFPlusSMSR);
    shader.setUniform("RPCFPlusRSMSS", t == RPCFPlusRSMSS);
    shader.setUniform("EDTSM", t == EDTSM);

    shader.bindTexture(7, "shadowMap", p.shadowMap);
}

void AppContext::configureSeparableFilterUniforms(const ShaderProgram &shader, std::span<const float> kernel,
                                                  bool horizontal, bool vertical, float sigmaSpace,
                                                  float sigmaColor) const {
    shader.use();
    shader.setUniform("order", static_cast<int>(kernel.size()));
    shader.setUniform("horizontal", horizontal);
    shader.setUniform("vertical", vertical);
    shader.setUniformArray("kernel", kernel);
    shader.setUniform("sigmaSpace", sigmaSpace);
    shader.setUniform("sigmaColor", sigmaColor);
}

void AppContext::configureSeparableFilterUniforms(const ShaderProgram &shader, int order, bool horizontal,
                                                  bool vertical, float intensity) const {
    shader.use();
    shader.setUniform("order", order);
    shader.setUniform("horizontal", horizontal);
    shader.setUniform("vertical", vertical);
    shader.setUniform("shadowIntensity", intensity);
    shader.setUniform("separableFilter", (horizontal && vertical) ? 0 : 1);
}

void AppContext::renderGBuffer(const glm::vec3 &shadingLightPos) {
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    gBufferFBO.bind();
    glViewport(0, 0, windowWidth, windowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    commonGBufferShader.use();
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);

    const glm::mat4 proj = cameraProjectionMatrix();
    const glm::mat4 view = cameraViewMatrix();
    const glm::mat4 model = applySceneTransform(glm::mat4(1.0f));
    configurePhongUniforms(commonGBufferShader, proj, view, model, shadingLightPos, true);
    sceneBuffers.draw(commonGBufferShader, *scene, sceneTextures);

    ShaderProgram::unbind();
    Framebuffer::unbind();
}

void AppContext::renderDeferredShading(GLuint shadowIntensityTex, const glm::vec3 &shadingLightPos) {
    glBindFramebuffer(GL_FRAMEBUFFER, outputFBO);
    glViewport(0, 0, windowWidth, windowHeight);
    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    commonPhongShadingShader.use();
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);

    const glm::mat4 proj = cameraProjectionMatrix();
    const glm::mat4 view = cameraViewMatrix();
    const glm::mat4 model = applySceneTransform(glm::mat4(1.0f));

    configureGBufferUniforms(commonPhongShadingShader, shadowIntensityTex);
    commonPhongShadingShader.setUniform("shadowIntensity", shadowParams.shadowIntensity);
    configurePhongUniforms(commonPhongShadingShader, proj, view, model, shadingLightPos, true);
    fullscreenQuad.draw();

    ShaderProgram::unbind();
}

void AppContext::renderSceneFromLightPOV(const ShaderProgram &shader, const glm::vec3 &lightEye,
                                         const glm::vec3 &lightLookAt, const glm::vec3 &lightUpVec, int smWidth,
                                         int smHeight, glm::mat4 &outLightMVP, glm::mat4 *outLightMV,
                                         glm::mat4 *outLightP) {
    glViewport(0, 0, smWidth, smHeight);
    shader.use();

    glPolygonOffset(4.0f, 20.0f);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);

    const float aspect = static_cast<float>(smWidth) / static_cast<float>(smHeight);
    const glm::mat4 proj = glm::perspective(glm::radians(fov), aspect, zNear, zFar);
    const glm::mat4 view = glm::lookAt(lightEye, lightLookAt, lightUpVec);
    const glm::mat4 model = applySceneTransform(glm::mat4(1.0f));

    const glm::vec2 depthBounds = computeLightDepthBounds(view, model);
    shadowParams.lightDepthMin = depthBounds.x;
    shadowParams.lightDepthMax = depthBounds.y;

    outLightMVP = proj * view * model;
    if (outLightMV != nullptr) {
        *outLightMV = view * model;
    }
    if (outLightP != nullptr) {
        *outLightP = proj;
    }

    if (shader.id() == commonDepthOnlyShader.id()) {
        shader.setUniform("MVP", outLightMVP);
        sceneBuffers.drawGeometryOnly();
        ShaderProgram::unbind();
        return;
    }

    if (shadowParams.technique == TechniqueId::VSM || shadowParams.technique == TechniqueId::MSM ||
        shadowParams.technique == TechniqueId::SAVSM || shadowParams.technique == TechniqueId::VSSM ||
        shadowParams.technique == TechniqueId::MSSM) {
        configureMomentsUniforms(shader);
    }

    configureLinearizationUniforms(shader);
    configurePhongUniforms(shader, proj, view, model, lightEye, false);
    sceneBuffers.drawGeometryOnly();
    ShaderProgram::unbind();
}

void AppContext::resetAllShadowParams(TechniqueId technique) {
    shadowParams.resetForTechnique(technique);
    shadowParams.vertexMap = gBufferVertexTex.id();
    shadowParams.normalMap = gBufferNormalTex.id();
    shadowParams.colorMap = gBufferColorTex.id();
    cameraNormalMatrix = glm::mat3(1.0f);
    hasCameraNormalMatrix = false;
}

void AppContext::ensurePba2DInitialized() {
    pba2D.ensureInitialized(windowWidth, windowHeight);
}

void AppContext::cleanup() {
    pba2D.reset();
    pcfSampler.reset();
    shadowCompareNearestSampler.reset();

    fullscreenQuad.reset();
    sceneBuffers.reset();
    sceneTextures.clear();

    gBufferFBO.reset();
    gBufferDepthTex.reset();
    gBufferVertexTex.reset();
    gBufferNormalTex.reset();
    gBufferColorTex.reset();

    commonSceneShader.reset();
    commonDepthOnlyShader.reset();
    commonGBufferShader.reset();
    commonPhongShadingShader.reset();

    scene.reset();
    sceneLoader.reset();
}
