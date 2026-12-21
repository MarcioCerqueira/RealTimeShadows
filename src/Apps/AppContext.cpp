#include "Apps/AppContext.h"

#include <algorithm>
#include <array>
#include <print>
#include <ranges>
#include <utility>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#ifdef RTS_HAS_CUDA
#include <cuda_runtime_api.h>
#include "EDT/pba2D.h"
#endif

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
    glShadeModel(GL_SMOOTH);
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
    gBufferNormalTex.createRGBA32F(windowWidth, windowHeight, GL_NEAREST);
    gBufferColorTex.createRGBA32F(windowWidth, windowHeight, GL_NEAREST);
    gBufferDepthTex.createDepth32F(windowWidth, windowHeight);
    gBufferFBO.create(gBufferDepthTex.id(), {gBufferVertexTex.id(), gBufferNormalTex.id(), gBufferColorTex.id()});

    shadowParams.vertexMap = gBufferVertexTex.id();
    shadowParams.normalMap = gBufferNormalTex.id();
    shadowParams.colorMap = gBufferColorTex.id();

    commonSceneShader = ShaderProgram::load("Shaders/Common/Scene.vert", "Shaders/Common/Scene.frag");
    commonGBufferShader = ShaderProgram::load("Shaders/Common/GBuffer.vert", "Shaders/Common/GBuffer.frag");
    commonPhongShadingShader = ShaderProgram::loadFullscreen("Shaders/Common/PhongShading.frag");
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

void AppContext::configureLinearizationUniforms(const ShaderProgram &shader) const {
    shader.setUniform("zNear", static_cast<int>(zNear));
    shader.setUniform("zFar", static_cast<int>(zFar));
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

    glm::mat4 mQuantization;
    mQuantization[0][0] = -2.07224649f;
    mQuantization[0][1] = 32.2370378f;
    mQuantization[0][2] = -68.5710746f;
    mQuantization[0][3] = 39.3703274f;
    mQuantization[1][0] = 13.7948857f;
    mQuantization[1][1] = -59.4683976f;
    mQuantization[1][2] = 82.035975f;
    mQuantization[1][3] = -35.3649032f;
    mQuantization[2][0] = 0.105877704f;
    mQuantization[2][1] = -1.90774663f;
    mQuantization[2][2] = 9.34965551f;
    mQuantization[2][3] = -6.65434907f;
    mQuantization[3][0] = 9.79240621f;
    mQuantization[3][1] = -33.76521106f;
    mQuantization[3][2] = 47.9456097f;
    mQuantization[3][3] = -23.9728048f;

    mQuantization = glm::transpose(mQuantization);
    const glm::mat4 mQuantizationInverse = glm::inverse(mQuantization);

    shader.setUniform("VSM", isVSM);
    shader.setUniform("MSM", isMSM);
    shader.setUniform("SAVSM", isSAVSM);
    shader.setUniform("VSSM", isVSSM);
    shader.setUniform("MSSM", isMSSM);

    if (isMSM) {
        shader.setUniform("tQuantization", glm::vec4(0.0359558848f, 0.0f, 0.0f, 0.0f));
        shader.setUniform("mQuantization", mQuantization);
        shader.setUniform("mQuantizationInverse", mQuantizationInverse);
    }

    if (isMSSM) {
        shader.setUniform("momentTranslationVector", glm::vec4(0.0359558848f, 0.0f, 0.0f, 0.0f));
        shader.setUniform("momentRotationMatrix", mQuantization);
        shader.setUniform("momentInverseRotationMatrix", mQuantizationInverse);
    }
}

void AppContext::configurePhongUniforms(const ShaderProgram &shader, const glm::mat4 &proj, const glm::mat4 &view,
                                        const glm::mat4 &model, const glm::vec3 &lightPos,
                                        bool updateCameraNormalMatrix) {
    const glm::mat4 mvp = proj * view * model;
    const glm::mat4 mv = view * model;

    if (updateCameraNormalMatrix && !hasCameraNormalMatrix) {
        cameraNormalMatrix = glm::inverseTranspose(glm::mat3(mv));
        hasCameraNormalMatrix = true;
    }

    shader.setUniform("fov", fov);
    shader.setUniform("MVP", mvp);
    shader.setUniform("inverseMVP", glm::inverse(mvp));
    shader.setUniform("MV", mv);
    shader.setUniform("normalMatrix", cameraNormalMatrix);
    shader.setUniform("lightPosition", lightPos);
    shader.setUniform("cameraPosition", cameraEye);
}

void AppContext::configureGBufferUniforms(const ShaderProgram &shader, GLuint optionalShadowTex) const {
    shader.bindTexture(8, "vertexMap", gBufferVertexTex.id());
    shader.bindTexture(9, "normalMap", gBufferNormalTex.id());
    shader.bindTexture(10, "colorMap", gBufferColorTex.id());

    if (optionalShadowTex != 0) {
        shader.setUniform("hardShadowMap", 11);
        shader.setUniform("shadowIntensityMap", 11);
        glActiveTexture(GL_TEXTURE11);
        glBindTexture(GL_TEXTURE_2D, optionalShadowTex);
    }

    for (GLenum unit : std::array{GL_TEXTURE8, GL_TEXTURE9, GL_TEXTURE10}) {
        glActiveTexture(unit);
        glDisable(GL_TEXTURE_2D);
    }
    if (optionalShadowTex != 0) {
        glActiveTexture(GL_TEXTURE11);
        glDisable(GL_TEXTURE_2D);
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
    const glm::mat4 invLightMVP = glm::inverse(biasedLightMVP);

    shader.setUniform("lightMVP", biasedLightMVP);
    shader.setUniform("lightMV", p.lightMV);
    shader.setUniform("lightP", p.lightP);
    shader.setUniform("lightMVPInv", invLightMVP);
    shader.setUniform("inverseLightMVP", invLightMVP);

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
            auto lightTrans =
                std::views::zip(std::span{p.lightMVPs}.first(count), std::span{p.accFactor}.first(count)) |
                std::views::transform([&](const auto &sample) {
                    const auto &[lightMvp, acc] = sample;
                    const glm::mat4 sampleMVP = bias * lightMvp;
                    glm::vec4 trans(sampleMVP[3][0], sampleMVP[3][1], sampleMVP[3][2], sampleMVP[3][3]);
                    if (isAdaptive) {
                        trans[3] += acc * 10'000.0f;
                    }
                    return trans;
                }) |
                std::ranges::to<std::vector>();
            shader.setUniformArray("lightMVPTrans", lightTrans);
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
        shader.setUniform("filterThreshold", static_cast<GLint>(p.filterThreshold));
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

    if (p.renderFromGBuffer) {
        shader.bindTexture(8, "vertexMap", gBufferVertexTex.id());
        shader.bindTexture(9, "normalMap", gBufferNormalTex.id());
        shader.bindTexture(10, "colorMap", gBufferColorTex.id());

        if (p.useSoftShadowMap) {
            shader.setUniform("softShadowMap", 1);
            shader.setUniform("shadowIntensityMap", 1);
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, p.softShadowMap);
        } else if (screenSpace && (p.useHardShadowMap || p.usePartialAverageBlockerDepthMap)) {
            shader.bindTexture(1, "hardShadowMap", p.hardShadowMap);
        } else if (isSoftMomentOrExp) {
            shader.bindTexture(1, "SATShadowMap", p.SATShadowMap);
        }
    }

    if (p.useHierarchicalShadowMap) {
        shader.bindTexture(11, "hierarchicalShadowMap", p.hierarchicalShadowMap);
    } else if (isMonteCarlo || isAdaptive) {
        shader.bindTexture(11, "shadowMapArray", p.shadowMapArray, GL_TEXTURE_2D_ARRAY);
    }

    if (p.revectorizationQuadTreeEvaluation) {
        shader.setUniform("discontinuityMapArray", 12);
        shader.setUniform("visibilityMap", 13);
    }
    if (isRBAdaptive) {
        glActiveTexture(GL_TEXTURE12);
        glBindTexture(GL_TEXTURE_2D_ARRAY, p.discontinuityMapArray);
        glActiveTexture(GL_TEXTURE13);
        glBindTexture(GL_TEXTURE_2D, p.visibilityMap);
    }

    configureLinearizationUniforms(shader);

    glActiveTexture(GL_TEXTURE0);
    glDisable(GL_TEXTURE_2D);

    if (p.renderFromGBuffer) {
        for (GLenum unit : std::array{GL_TEXTURE8, GL_TEXTURE9, GL_TEXTURE10}) {
            glActiveTexture(unit);
            glDisable(GL_TEXTURE_2D);
        }
        if ((screenSpace && (p.useHardShadowMap || p.usePartialAverageBlockerDepthMap)) || isSoftMomentOrExp) {
            glActiveTexture(GL_TEXTURE1);
            glDisable(GL_TEXTURE_2D);
        }
    }

    if (p.useHierarchicalShadowMap) {
        glActiveTexture(GL_TEXTURE11);
        glDisable(GL_TEXTURE_2D);
    } else if (isMonteCarlo && isAdaptive) {
        glActiveTexture(GL_TEXTURE11);
        glDisable(GL_TEXTURE_2D_ARRAY);
    }

    if (isRBAdaptive) {
        glActiveTexture(GL_TEXTURE12);
        glDisable(GL_TEXTURE_2D_ARRAY);
        glActiveTexture(GL_TEXTURE13);
        glDisable(GL_TEXTURE_2D);
    }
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

    shader.bindTexture(7, "shadowMap", p.shadowMap, GL_TEXTURE_2D, true);
    glActiveTexture(GL_TEXTURE7);
    glDisable(GL_TEXTURE_2D);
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
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    gBufferFBO.bind();
    glViewport(0, 0, windowWidth, windowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    commonGBufferShader.use();
    glDisable(GL_LIGHTING);
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);

    const glm::mat4 proj = cameraProjectionMatrix();
    const glm::mat4 view = cameraViewMatrix();
    const glm::mat4 model = applySceneTransform(glm::mat4(1.0f));
    configureShadowUniforms(commonGBufferShader);
    configurePhongUniforms(commonGBufferShader, proj, view, model, shadingLightPos, true);
    sceneBuffers.draw(commonGBufferShader, *scene, sceneTextures);

    ShaderProgram::unbind();
    Framebuffer::unbind();
}

void AppContext::renderDeferredShading(GLuint shadowIntensityTex, const glm::vec3 &shadingLightPos) {
    glBindFramebuffer(GL_FRAMEBUFFER, outputFBO);
    glViewport(0, 0, windowWidth, windowHeight);
    glClearColor(0.63f, 0.82f, 0.96f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    commonPhongShadingShader.use();
    glDisable(GL_LIGHTING);
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);

    const glm::mat4 proj = cameraProjectionMatrix();
    const glm::mat4 view = cameraViewMatrix();
    const glm::mat4 model = applySceneTransform(glm::mat4(1.0f));

    configureGBufferUniforms(commonPhongShadingShader, shadowIntensityTex);
    commonPhongShadingShader.setUniform("shadowIntensity", shadowParams.shadowIntensity);
    configurePhongUniforms(commonPhongShadingShader, proj, view, model, shadingLightPos, true);
    fullscreenQuad.draw(commonPhongShadingShader);

    ShaderProgram::unbind();
}

void AppContext::renderSceneFromLightPOV(const ShaderProgram &shader, const glm::vec3 &lightEye,
                                         const glm::vec3 &lightLookAt, const glm::vec3 &lightUpVec, int smWidth,
                                         int smHeight, glm::mat4 &outLightMVP, glm::mat4 *outLightMV,
                                         glm::mat4 *outLightP) {
    glViewport(0, 0, smWidth, smHeight);
    shader.use();

    if (shadowParams.technique == TechniqueId::VSM || shadowParams.technique == TechniqueId::MSM ||
        shadowParams.technique == TechniqueId::SAVSM || shadowParams.technique == TechniqueId::VSSM ||
        shadowParams.technique == TechniqueId::MSSM) {
        configureMomentsUniforms(shader);
        configureLinearizationUniforms(shader);
    } else if (shadowParams.technique == TechniqueId::ESM || shadowParams.technique == TechniqueId::EVSM ||
               shadowParams.technique == TechniqueId::ESSM) {
        configureLinearizationUniforms(shader);
    }

    glPolygonOffset(4.0f, 20.0f);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glDisable(GL_LIGHTING);
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);

    const float aspect = static_cast<float>(smWidth) / static_cast<float>(smHeight);
    const glm::mat4 proj = glm::perspective(glm::radians(fov), aspect, zNear, zFar);
    const glm::mat4 view = glm::lookAt(lightEye, lightLookAt, lightUpVec);
    const glm::mat4 model = applySceneTransform(glm::mat4(1.0f));

    outLightMVP = proj * view * model;
    if (outLightMV != nullptr) {
        *outLightMV = view * model;
    }
    if (outLightP != nullptr) {
        *outLightP = proj;
    }

    configurePhongUniforms(shader, proj, view, model, lightEye, false);
    sceneBuffers.draw(shader, *scene, sceneTextures);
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

void AppContext::ensureCudaPbaInitialized() {
#ifdef RTS_HAS_CUDA
    if (!cudaPbaInitialized) {
        cudaSetDevice(0);
        pba2DInitialization(windowWidth, windowHeight);
        cudaPbaInitialized = true;
    }
#endif
}

void AppContext::cleanup() {
#ifdef RTS_HAS_CUDA
    if (std::exchange(cudaPbaInitialized, false)) {
        pba2DDeinitialization();
    }
#endif

    fullscreenQuad.reset();
    sceneBuffers.reset();
    sceneTextures.clear();

    gBufferFBO.reset();
    gBufferDepthTex.reset();
    gBufferVertexTex.reset();
    gBufferNormalTex.reset();
    gBufferColorTex.reset();

    commonSceneShader.reset();
    commonGBufferShader.reset();
    commonPhongShadingShader.reset();

    scene.reset();
    sceneLoader.reset();
}
