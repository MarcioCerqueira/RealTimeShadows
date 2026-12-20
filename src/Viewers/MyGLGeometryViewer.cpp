#include "Viewers/MyGLGeometryViewer.h"

#include <algorithm>
#include <string>
#include <vector>

namespace {

glm::mat4 makeBiasMatrix() {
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

} // namespace

void MyGLGeometryViewer::configureAmbient(int windowWidth, int windowHeight) {
    projection =
        glm::perspective(fov, static_cast<GLfloat>(windowWidth) / static_cast<GLfloat>(windowHeight), zNear, zFar);
    view = glm::lookAt(eye, look, up);
    model = glm::mat4(1.0f);

    glDisable(GL_LIGHTING);
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
}

void MyGLGeometryViewer::configureGBuffer(const ShadowParams &shadowParams) {
    const GLint vertexMap = glGetUniformLocation(shaderProg, "vertexMap");
    glUniform1i(vertexMap, 8);
    const GLint normalMap = glGetUniformLocation(shaderProg, "normalMap");
    glUniform1i(normalMap, 9);
    const GLint colorMap = glGetUniformLocation(shaderProg, "colorMap");
    glUniform1i(colorMap, 10);

    if (shadowParams.useHardShadowMap) {
        const GLint hardShadowMap = glGetUniformLocation(shaderProg, "hardShadowMap");
        glUniform1i(hardShadowMap, 11);
        const GLint shadowIntensityMap = glGetUniformLocation(shaderProg, "shadowIntensityMap");
        glUniform1i(shadowIntensityMap, 11);
    }

    glActiveTexture(GL_TEXTURE8);
    glBindTexture(GL_TEXTURE_2D, shadowParams.vertexMap);

    glActiveTexture(GL_TEXTURE9);
    glBindTexture(GL_TEXTURE_2D, shadowParams.normalMap);

    glActiveTexture(GL_TEXTURE10);
    glBindTexture(GL_TEXTURE_2D, shadowParams.colorMap);

    if (shadowParams.useHardShadowMap) {
        glActiveTexture(GL_TEXTURE11);
        glBindTexture(GL_TEXTURE_2D, shadowParams.hardShadowMap);
    }

    glActiveTexture(GL_TEXTURE8);
    glDisable(GL_TEXTURE_2D);

    glActiveTexture(GL_TEXTURE9);
    glDisable(GL_TEXTURE_2D);

    glActiveTexture(GL_TEXTURE10);
    glDisable(GL_TEXTURE_2D);

    if (shadowParams.useHardShadowMap) {
        glActiveTexture(GL_TEXTURE11);
        glDisable(GL_TEXTURE_2D);
    }
}

void MyGLGeometryViewer::configureLight() {
    const std::array<GLfloat, 4> ambient = {{0.1f, 0.1f, 0.1f, 1.0f}};
    const std::array<GLfloat, 4> diffuse = {{0.9f, 0.9f, 0.9f, 1.0f}};
    const std::array<GLfloat, 4> specular = {{1.0f, 1.0f, 1.0f, 1.0f}};
    const std::array<GLfloat, 4> position = {{10.0f, 40.0f, 0.0f, 1.0f}};

    const std::array<GLfloat, 4> specularity = {{1.0f, 1.0f, 1.0f, 1.0f}};
    const GLint shininess = 60;

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);

    glShadeModel(GL_SMOOTH);

    glMaterialfv(GL_FRONT, GL_SPECULAR, specularity.data());
    glMateriali(GL_FRONT, GL_SHININESS, shininess);

    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, ambient.data());

    glLightfv(GL_LIGHT0, GL_AMBIENT, ambient.data());
    glLightfv(GL_LIGHT0, GL_DIFFUSE, diffuse.data());
    glLightfv(GL_LIGHT0, GL_SPECULAR, specular.data());
    glLightfv(GL_LIGHT0, GL_POSITION, position.data());

    glEnable(GL_COLOR_MATERIAL);
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_DEPTH_TEST);
}

void MyGLGeometryViewer::configureLinearization() {
    const GLint zNearID = glGetUniformLocation(shaderProg, "zNear");
    glUniform1i(zNearID, static_cast<GLint>(zNear));
    const GLint zFarID = glGetUniformLocation(shaderProg, "zFar");
    glUniform1i(zFarID, static_cast<GLint>(zFar));
    const GLint fovID = glGetUniformLocation(shaderProg, "fov");
    glUniform1f(fovID, fov);
}

void MyGLGeometryViewer::configureMoments(const ShadowParams &shadowParams) {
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

    const GLint shadowMapVSMID = glGetUniformLocation(shaderProg, "VSM");
    glUniform1i(shadowMapVSMID, shadowParams.VSM ? 1 : 0);
    const GLint shadowMapMSMID = glGetUniformLocation(shaderProg, "MSM");
    glUniform1i(shadowMapMSMID, shadowParams.MSM ? 1 : 0);

    const GLint shadowMapSAVSMID = glGetUniformLocation(shaderProg, "SAVSM");
    glUniform1i(shadowMapSAVSMID, shadowParams.SAVSM ? 1 : 0);
    const GLint shadowMapVSSMID = glGetUniformLocation(shaderProg, "VSSM");
    glUniform1i(shadowMapVSSMID, shadowParams.VSSM ? 1 : 0);
    const GLint shadowMapMSSMID = glGetUniformLocation(shaderProg, "MSSM");
    glUniform1i(shadowMapMSSMID, shadowParams.MSSM ? 1 : 0);

    if (shadowParams.MSM) {
        const GLint tQuantizationID = glGetUniformLocation(shaderProg, "tQuantization");
        glUniform4f(tQuantizationID, 0.0359558848f, 0.0f, 0.0f, 0.0f);
        const GLint mQuantizationID = glGetUniformLocation(shaderProg, "mQuantization");
        glUniformMatrix4fv(mQuantizationID, 1, GL_FALSE, &mQuantization[0][0]);
        const GLint mQuantizationInverseID = glGetUniformLocation(shaderProg, "mQuantizationInverse");
        glUniformMatrix4fv(mQuantizationInverseID, 1, GL_FALSE, &mQuantizationInverse[0][0]);
    }

    if (shadowParams.MSSM) {
        const GLint tQuantizationID = glGetUniformLocation(shaderProg, "momentTranslationVector");
        glUniform4f(tQuantizationID, 0.0359558848f, 0.0f, 0.0f, 0.0f);
        const GLint mQuantizationID = glGetUniformLocation(shaderProg, "momentRotationMatrix");
        glUniformMatrix4fv(mQuantizationID, 1, GL_FALSE, &mQuantization[0][0]);
        const GLint mQuantizationInverseID = glGetUniformLocation(shaderProg, "momentInverseRotationMatrix");
        glUniformMatrix4fv(mQuantizationInverseID, 1, GL_FALSE, &mQuantizationInverse[0][0]);
    }
}

void MyGLGeometryViewer::configurePhong(const glm::vec3 &lightPosition, const glm::vec3 &cameraPosition) {
    const glm::mat4 mvp = projection * view * model;
    const glm::mat4 mv = view * model;

    if (isCameraViewpoint && !hasNormalMatrixBeenSet) {
        normalMatrix = glm::inverseTranspose(glm::mat3(mv));
        hasNormalMatrixBeenSet = true;
    }

    const GLint fovID = glGetUniformLocation(shaderProg, "fov");
    glUniform1f(fovID, fov);
    const GLint mvpId = glGetUniformLocation(shaderProg, "MVP");
    glUniformMatrix4fv(mvpId, 1, GL_FALSE, &mvp[0][0]);
    const glm::mat4 invMvp = glm::inverse(mvp);
    const GLint inverseMVPID = glGetUniformLocation(shaderProg, "inverseMVP");
    glUniformMatrix4fv(inverseMVPID, 1, GL_FALSE, &invMvp[0][0]);
    const GLint mvId = glGetUniformLocation(shaderProg, "MV");
    glUniformMatrix4fv(mvId, 1, GL_FALSE, &mv[0][0]);
    const GLint nMId = glGetUniformLocation(shaderProg, "normalMatrix");
    glUniformMatrix3fv(nMId, 1, GL_FALSE, &normalMatrix[0][0]);
    const GLint lightId = glGetUniformLocation(shaderProg, "lightPosition");
    glUniform3f(lightId, lightPosition[0], lightPosition[1], lightPosition[2]);
    const GLint cameraLightId = glGetUniformLocation(shaderProg, "cameraPosition");
    glUniform3f(cameraLightId, cameraPosition[0], cameraPosition[1], cameraPosition[2]);
}

void MyGLGeometryViewer::configureShadow(const ShadowParams &shadowParams) {
    const bool screenSpace = shadowParams.SSPCSS || shadowParams.SSABSS || shadowParams.SSSM || shadowParams.SSRBSSM ||
                             shadowParams.SSEDTSSM;

    const glm::mat4 bias = makeBiasMatrix();
    const glm::mat4 biasedLightMVP = bias * shadowParams.lightMVP;
    const GLint lightMVPID = glGetUniformLocation(shaderProg, "lightMVP");
    glUniformMatrix4fv(lightMVPID, 1, GL_FALSE, &biasedLightMVP[0][0]);
    const GLint lightMVID = glGetUniformLocation(shaderProg, "lightMV");
    glUniformMatrix4fv(lightMVID, 1, GL_FALSE, &shadowParams.lightMV[0][0]);
    const GLint lightPID = glGetUniformLocation(shaderProg, "lightP");
    glUniformMatrix4fv(lightPID, 1, GL_FALSE, &shadowParams.lightP[0][0]);
    const glm::mat4 invLightMVP = glm::inverse(biasedLightMVP);
    const GLint lightMVPInvID = glGetUniformLocation(shaderProg, "lightMVPInv");
    glUniformMatrix4fv(lightMVPInvID, 1, GL_FALSE, &invLightMVP[0][0]);
    const GLint inverseMVPID = glGetUniformLocation(shaderProg, "inverseLightMVP");
    glUniformMatrix4fv(inverseMVPID, 1, GL_FALSE, &invLightMVP[0][0]);

    if (shadowParams.adaptiveSampling && shadowParams.quadTreeEvaluation) {
        const GLint indexID = glGetUniformLocation(shaderProg, "shadowMapIndices");
        glUniform1iv(indexID, ShadowParams::kQuadTreeCorners, shadowParams.localQuadTreeHash.data());
        const GLint lightMVPsID = glGetUniformLocation(shaderProg, "lightMVPs");
        std::array<glm::mat4, ShadowParams::kQuadTreeCorners> quadTreeLightMVPs;
        for (size_t index = 0; index < quadTreeLightMVPs.size(); index++) {
            const int hashIndex = shadowParams.localQuadTreeHash[index];
            if (hashIndex >= 0 && hashIndex < ShadowParams::kMaxLightSamples) {
                quadTreeLightMVPs[index] = bias * shadowParams.lightMVPs[static_cast<size_t>(hashIndex)];
            } else {
                quadTreeLightMVPs[index] = glm::mat4(1.0f);
            }
        }
        glUniformMatrix4fv(lightMVPsID, ShadowParams::kQuadTreeCorners, GL_FALSE, &quadTreeLightMVPs[0][0][0]);
    } else if (shadowParams.monteCarlo || (shadowParams.adaptiveSampling && !shadowParams.quadTreeEvaluation)) {
        const GLint lightMVPTransID = glGetUniformLocation(shaderProg, "lightMVPTrans");
        const int sampleCount = std::max(0, std::min(shadowParams.numberOfSamples, ShadowParams::kMaxLightSamples));
        if (sampleCount > 0) {
            std::vector<glm::vec4> lightTrans(static_cast<size_t>(sampleCount));
            for (size_t index = 0; index < static_cast<size_t>(sampleCount); index++) {
                const glm::mat4 sampleMVP = bias * shadowParams.lightMVPs[index];
                lightTrans[index] = glm::vec4(sampleMVP[3][0], sampleMVP[3][1], sampleMVP[3][2], sampleMVP[3][3]);
                if (shadowParams.adaptiveSampling) {
                    lightTrans[index][3] += shadowParams.accFactor[index] * 10000.0f;
                }
            }
            glUniform4fv(lightMVPTransID, sampleCount, &lightTrans[0][0]);
        }
    }

    const GLint shadowMapWidthID = glGetUniformLocation(shaderProg, "shadowMapWidth");
    glUniform1i(shadowMapWidthID, shadowParams.shadowMapWidth);
    const GLint shadowMapHeightID = glGetUniformLocation(shaderProg, "shadowMapHeight");
    glUniform1i(shadowMapHeightID, shadowParams.shadowMapHeight);
    const GLint windowWidthID = glGetUniformLocation(shaderProg, "windowWidth");
    glUniform1i(windowWidthID, shadowParams.windowWidth);
    const GLint windowHeightID = glGetUniformLocation(shaderProg, "windowHeight");
    glUniform1i(windowHeightID, shadowParams.windowHeight);
    const GLint shadowIntensityID = glGetUniformLocation(shaderProg, "shadowIntensity");
    glUniform1f(shadowIntensityID, shadowParams.shadowIntensity);

    // Hard shadow mapping uniforms
    const GLint shadowMapBilinearID = glGetUniformLocation(shaderProg, "bilinearPCF");
    glUniform1i(shadowMapBilinearID, shadowParams.bilinearPCF ? 1 : 0);
    const GLint shadowMapTriCubicID = glGetUniformLocation(shaderProg, "tricubicPCF");
    glUniform1i(shadowMapTriCubicID, shadowParams.tricubicPCF ? 1 : 0);
    const GLint shadowMapESMID = glGetUniformLocation(shaderProg, "ESM");
    glUniform1i(shadowMapESMID, shadowParams.ESM ? 1 : 0);
    const GLint shadowMapEVSMID = glGetUniformLocation(shaderProg, "EVSM");
    glUniform1i(shadowMapEVSMID, shadowParams.EVSM ? 1 : 0);
    const GLint shadowMapNaiveID = glGetUniformLocation(shaderProg, "naive");
    glUniform1i(shadowMapNaiveID, shadowParams.naive ? 1 : 0);
    const GLint kernelOrderID = glGetUniformLocation(shaderProg, "kernelOrder");
    glUniform1i(kernelOrderID, shadowParams.kernelOrder);
    const GLint penumbraSizeID = glGetUniformLocation(shaderProg, "penumbraSize");
    glUniform1i(penumbraSizeID, shadowParams.penumbraSize);

    // Soft shadow mapping uniforms
    const GLint numberOfSamplesID = glGetUniformLocation(shaderProg, "numberOfSamples");
    glUniform1i(numberOfSamplesID, shadowParams.numberOfSamples);
    const GLint blockerSearchSizeID = glGetUniformLocation(shaderProg, "blockerSearchSize");
    glUniform1i(blockerSearchSizeID, shadowParams.blockerSearchSize - (screenSpace ? 1 : 0));
    const GLint kernelSizeID = glGetUniformLocation(shaderProg, "kernelSize");
    glUniform1i(kernelSizeID, shadowParams.kernelSize);
    const GLint lightSourceRadiusID = glGetUniformLocation(shaderProg, "lightSourceRadius");
    glUniform1i(lightSourceRadiusID, shadowParams.lightSourceRadius);

    if (shadowParams.SSSM) {
        const GLint blockerThresholdID = glGetUniformLocation(shaderProg, "blockerThreshold");
        glUniform1f(blockerThresholdID, shadowParams.blockerThreshold);
        const GLint filterThresholdID = glGetUniformLocation(shaderProg, "filterThreshold");
        glUniform1i(filterThresholdID, static_cast<GLint>(shadowParams.filterThreshold));
    } else if (shadowParams.RBSSM || shadowParams.SSRBSSM || shadowParams.revectorizationBasedAdaptiveSampling ||
               shadowParams.EDTSSM || shadowParams.SSEDTSSM) {
        const GLint maxSearch = glGetUniformLocation(shaderProg, "maxSearch");
        glUniform1i(maxSearch, shadowParams.maxSearch);
        const GLint depthThreshold = glGetUniformLocation(shaderProg, "depthThreshold");
        glUniform1f(depthThreshold, shadowParams.depthThreshold);
        const GLint shadowMapStep = glGetUniformLocation(shaderProg, "shadowMapStep");
        glUniform2f(shadowMapStep, 1.0f / static_cast<float>(shadowParams.shadowMapWidth),
                    1.0f / static_cast<float>(shadowParams.shadowMapHeight));
        const GLint currentShadowMapSampleID = glGetUniformLocation(shaderProg, "currentShadowMapSample");
        glUniform1i(currentShadowMapSampleID, shadowParams.currentShadowMapSample);
        const GLint quadTreeLevelID = glGetUniformLocation(shaderProg, "quadTreeLevel");
        glUniform1i(quadTreeLevelID, shadowParams.quadTreeLevel);
        const GLint RPCFID = glGetUniformLocation(shaderProg, "RPCF"); // revectorizationBasedAdaptiveSampling
        glUniform1i(RPCFID, shadowParams.RPCF ? 1 : 0);
    }

    const GLint SATID = glGetUniformLocation(shaderProg, "SAT");
    glUniform1i(SATID, shadowParams.SAT ? 1 : 0);
    const GLint monteCarloID = glGetUniformLocation(shaderProg, "monteCarlo");
    glUniform1i(monteCarloID, shadowParams.monteCarlo ? 1 : 0);
    const GLint adaptiveSamplingID = glGetUniformLocation(shaderProg, "adaptiveSampling");
    glUniform1i(adaptiveSamplingID, shadowParams.adaptiveSampling ? 1 : 0);
    const GLint adaptiveSamplingLowerAccuracyID = glGetUniformLocation(shaderProg, "adaptiveSamplingLowerAccuracy");
    glUniform1i(adaptiveSamplingLowerAccuracyID, shadowParams.adaptiveSamplingLowerAccuracy ? 1 : 0);
    const GLint PCSSID = glGetUniformLocation(shaderProg, "PCSS");
    glUniform1i(PCSSID, shadowParams.PCSS ? 1 : 0);
    const GLint ESSMID = glGetUniformLocation(shaderProg, "ESSM");
    glUniform1i(ESSMID, shadowParams.ESSM ? 1 : 0);
    const GLint SSPCSSID = glGetUniformLocation(shaderProg, "SSPCSS");
    glUniform1i(SSPCSSID, shadowParams.SSPCSS ? 1 : 0);
    const GLint SSABSSID = glGetUniformLocation(shaderProg, "SSABSS");
    glUniform1i(SSABSSID, shadowParams.SSABSS ? 1 : 0);
    const GLint SSSMID = glGetUniformLocation(shaderProg, "SSSM");
    glUniform1i(SSSMID, shadowParams.SSSM ? 1 : 0);
    const GLint SSRBSSMID = glGetUniformLocation(shaderProg, "SSRBSSM");
    glUniform1i(SSRBSSMID, shadowParams.SSRBSSM ? 1 : 0);
    const GLint SSEDTSSMID = glGetUniformLocation(shaderProg, "SSEDTSSM");
    glUniform1i(SSEDTSSMID, shadowParams.SSEDTSSM ? 1 : 0);

    configureMoments(shadowParams);
    const GLint shadowMap = glGetUniformLocation(shaderProg, "shadowMap");
    glUniform1i(shadowMap, 0);

    if (shadowParams.renderFromGBuffer) {
        const GLint vertexMap = glGetUniformLocation(shaderProg, "vertexMap");
        glUniform1i(vertexMap, 8);
        const GLint normalMap = glGetUniformLocation(shaderProg, "normalMap");
        glUniform1i(normalMap, 9);
        const GLint colorMap = glGetUniformLocation(shaderProg, "colorMap");
        glUniform1i(colorMap, 10);

        if (shadowParams.useSoftShadowMap) {
            const GLint accumulationMap = glGetUniformLocation(shaderProg, "softShadowMap");
            glUniform1i(accumulationMap, 1);
            const GLint shadowIntensityMap = glGetUniformLocation(shaderProg, "shadowIntensityMap");
            glUniform1i(shadowIntensityMap, 1);
        } else if (screenSpace && (shadowParams.useHardShadowMap || shadowParams.usePartialAverageBlockerDepthMap)) {
            const GLint hardShadowMap = glGetUniformLocation(shaderProg, "hardShadowMap");
            glUniform1i(hardShadowMap, 1);
        } else if (shadowParams.SAVSM || shadowParams.VSSM || shadowParams.ESSM || shadowParams.MSSM) {
            const GLint SATShadowMap = glGetUniformLocation(shaderProg, "SATShadowMap");
            glUniform1i(SATShadowMap, 1);
        }
    }

    if (shadowParams.useHierarchicalShadowMap) {
        const GLint hierarchicalShadowMap = glGetUniformLocation(shaderProg, "hierarchicalShadowMap");
        glUniform1i(hierarchicalShadowMap, 11);
    } else if (shadowParams.monteCarlo || shadowParams.adaptiveSampling) {
        const GLint shadowMapArray = glGetUniformLocation(shaderProg, "shadowMapArray");
        glUniform1i(shadowMapArray, 11);
    }

    if (shadowParams.revectorizationBasedQuadTreeEvaluation) {
        const GLint discontinuityMapArray = glGetUniformLocation(shaderProg, "discontinuityMapArray");
        glUniform1i(discontinuityMapArray, 12);
        const GLint visibilityMap = glGetUniformLocation(shaderProg, "visibilityMap");
        glUniform1i(visibilityMap, 13);
    }

    configureLinearization();

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, shadowParams.shadowMap);

    if (shadowParams.renderFromGBuffer) {
        glActiveTexture(GL_TEXTURE8);
        glBindTexture(GL_TEXTURE_2D, shadowParams.vertexMap);

        glActiveTexture(GL_TEXTURE9);
        glBindTexture(GL_TEXTURE_2D, shadowParams.normalMap);

        glActiveTexture(GL_TEXTURE10);
        glBindTexture(GL_TEXTURE_2D, shadowParams.colorMap);

        if (shadowParams.useSoftShadowMap) {
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, shadowParams.softShadowMap);
        } else if (screenSpace && (shadowParams.useHardShadowMap || shadowParams.usePartialAverageBlockerDepthMap)) {
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, shadowParams.hardShadowMap);
        } else if (shadowParams.SAVSM || shadowParams.VSSM || shadowParams.ESSM || shadowParams.MSSM) {
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, shadowParams.SATShadowMap);
        }
    }

    if (shadowParams.useHierarchicalShadowMap) {
        glActiveTexture(GL_TEXTURE11);
        glBindTexture(GL_TEXTURE_2D, shadowParams.hierarchicalShadowMap);
    } else if (shadowParams.monteCarlo || shadowParams.adaptiveSampling) {
        glActiveTexture(GL_TEXTURE11);
        glBindTexture(GL_TEXTURE_2D_ARRAY, shadowParams.shadowMapArray);
    }

    if (shadowParams.revectorizationBasedAdaptiveSampling) {
        glActiveTexture(GL_TEXTURE12);
        glBindTexture(GL_TEXTURE_2D_ARRAY, shadowParams.discontinuityMapArray);
        glActiveTexture(GL_TEXTURE13);
        glBindTexture(GL_TEXTURE_2D, shadowParams.visibilityMap);
    }

    glActiveTexture(GL_TEXTURE0);
    glDisable(GL_TEXTURE_2D);

    if (shadowParams.renderFromGBuffer) {
        glActiveTexture(GL_TEXTURE8);
        glDisable(GL_TEXTURE_2D);

        glActiveTexture(GL_TEXTURE9);
        glDisable(GL_TEXTURE_2D);

        glActiveTexture(GL_TEXTURE10);
        glDisable(GL_TEXTURE_2D);

        if ((screenSpace && (shadowParams.useHardShadowMap || shadowParams.usePartialAverageBlockerDepthMap)) ||
            (shadowParams.SAVSM || shadowParams.VSSM || shadowParams.ESSM || shadowParams.MSSM)) {
            glActiveTexture(GL_TEXTURE1);
            glDisable(GL_TEXTURE_2D);
        }
    }

    if (shadowParams.useHierarchicalShadowMap) {
        glActiveTexture(GL_TEXTURE11);
        glDisable(GL_TEXTURE_2D);
    } else if (shadowParams.monteCarlo && shadowParams.adaptiveSampling) {
        glActiveTexture(GL_TEXTURE11);
        glDisable(GL_TEXTURE_2D_ARRAY);
    }

    if (shadowParams.revectorizationBasedAdaptiveSampling) {
        glActiveTexture(GL_TEXTURE12);
        glDisable(GL_TEXTURE_2D_ARRAY);
        glActiveTexture(GL_TEXTURE13);
        glDisable(GL_TEXTURE_2D);
    }
}

void MyGLGeometryViewer::configureRevectorization(const ShadowParams &shadowParams, int imageWidth, int imageHeight) {
    const glm::mat4 bias = makeBiasMatrix();
    const glm::mat4 biasedLightMVP = bias * shadowParams.lightMVP;
    const glm::mat4 inverseMVP = glm::inverse(biasedLightMVP);

    const GLint width = glGetUniformLocation(shaderProg, "width");
    glUniform1i(width, imageWidth);
    const GLint height = glGetUniformLocation(shaderProg, "height");
    glUniform1i(height, imageHeight);
    const GLint shadowMapWidth = glGetUniformLocation(shaderProg, "shadowMapWidth");
    glUniform1i(shadowMapWidth, shadowParams.shadowMapWidth);
    const GLint shadowMapHeight = glGetUniformLocation(shaderProg, "shadowMapHeight");
    glUniform1i(shadowMapHeight, shadowParams.shadowMapHeight);
    const GLint shadowMapStep = glGetUniformLocation(shaderProg, "shadowMapStep");
    glUniform2f(shadowMapStep, 1.0f / static_cast<float>(shadowParams.shadowMapWidth),
                1.0f / static_cast<float>(shadowParams.shadowMapHeight));
    const GLint maxSearch = glGetUniformLocation(shaderProg, "maxSearch");
    glUniform1i(maxSearch, shadowParams.maxSearch);
    const GLint depthThreshold = glGetUniformLocation(shaderProg, "depthThreshold");
    glUniform1f(depthThreshold, shadowParams.depthThreshold);
    const GLint shadowIntensityID = glGetUniformLocation(shaderProg, "shadowIntensity");
    glUniform1f(shadowIntensityID, shadowParams.shadowIntensity);
    const GLint lightMVPID = glGetUniformLocation(shaderProg, "lightMVP");
    glUniformMatrix4fv(lightMVPID, 1, GL_FALSE, &biasedLightMVP[0][0]);
    const GLint inverseLightMVPID = glGetUniformLocation(shaderProg, "inverseLightMVP");
    glUniformMatrix4fv(inverseLightMVPID, 1, GL_FALSE, &inverseMVP[0][0]);
    const GLint kernelOrderID = glGetUniformLocation(shaderProg, "kernelOrder");
    glUniform1i(kernelOrderID, shadowParams.kernelOrder);
    const GLint penumbraSizeID = glGetUniformLocation(shaderProg, "penumbraSize");
    glUniform1i(penumbraSizeID, shadowParams.penumbraSize);

    const GLint RSMSSID = glGetUniformLocation(shaderProg, "RSMSS");
    glUniform1i(RSMSSID, shadowParams.RSMSS ? 1 : 0);
    const GLint SMSRID = glGetUniformLocation(shaderProg, "SMSR");
    glUniform1i(SMSRID, shadowParams.SMSR ? 1 : 0);
    const GLint RPCFID = glGetUniformLocation(shaderProg, "RPCFPlusSMSR");
    glUniform1i(RPCFID, shadowParams.RPCFPlusSMSR ? 1 : 0);
    const GLint RPCFSubCoordID = glGetUniformLocation(shaderProg, "RPCFPlusRSMSS");
    glUniform1i(RPCFSubCoordID, shadowParams.RPCFPlusRSMSS ? 1 : 0);
    const GLint EDTSMID = glGetUniformLocation(shaderProg, "EDTSM");
    glUniform1i(EDTSMID, shadowParams.EDTSM ? 1 : 0);
    const GLint shadowID = glGetUniformLocation(shaderProg, "shadowMap");
    glUniform1i(shadowID, 7);

    glActiveTexture(GL_TEXTURE7);
    glBindTexture(GL_TEXTURE_2D, shadowParams.shadowMap);
    glGenerateMipmap(GL_TEXTURE_2D);

    glActiveTexture(GL_TEXTURE7);
    glDisable(GL_TEXTURE_2D);
}

void MyGLGeometryViewer::drawPlane(float x, float /*y*/, float z) {
    glBegin(GL_QUADS);
    glVertex3f(-x, 0.0f, -z);
    glVertex3f(+x, 0.0f, -z);
    glVertex3f(+x, 0.0f, +z);
    glVertex3f(-x, 0.0f, +z);
    glEnd();
}

void MyGLGeometryViewer::drawMesh(const std::array<GLuint, 5> &VBOs, const Mesh &mesh,
                                  const std::array<GLuint, 4> &textures) {
    const int numberOfIndices = mesh.getIndicesSize();
    const int numberOfTexCoords = mesh.getTextureCoordsSize();
    const int numberOfColors = mesh.getColorsSize();
    const bool textureFromImage = mesh.textureFromImage();
    const int numberOfTextures = std::min(mesh.getNumberOfTextures(), static_cast<int>(textures.size()));

    const GLint textureFromImageID = glGetUniformLocation(shaderProg, "useTextureForColoring");
    glUniform1i(textureFromImageID, textureFromImage ? 1 : 0);

    const GLint colorID = glGetUniformLocation(shaderProg, "useMeshColor");
    glUniform1i(colorID, numberOfColors > 0 ? 1 : 0);

    if (textureFromImage) {
        for (int tex = 0; tex < numberOfTextures; tex++) {
            const std::string textureName = "texture" + std::to_string(tex);
            const GLint textureID = glGetUniformLocation(shaderProg, textureName.c_str());
            glUniform1i(textureID, 2 + tex);
            glActiveTexture(GL_TEXTURE2 + tex);
            glBindTexture(GL_TEXTURE_2D, textures[static_cast<size_t>(tex)]);
        }
    }

    const GLint attributeVert = glGetAttribLocation(shaderProg, "vertex");
    glEnableVertexAttribArray(attributeVert);
    glBindBuffer(GL_ARRAY_BUFFER, VBOs[0]);
    glVertexAttribPointer(attributeVert, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

    const GLint attributeNorm = glGetAttribLocation(shaderProg, "normal");
    glEnableVertexAttribArray(attributeNorm);
    glBindBuffer(GL_ARRAY_BUFFER, VBOs[1]);
    glVertexAttribPointer(attributeNorm, 3, GL_FLOAT, GL_TRUE, 0, nullptr);

    GLint attributeUv = -1;
    if (numberOfTexCoords > 0) {
        attributeUv = glGetAttribLocation(shaderProg, "uv");
        glEnableVertexAttribArray(attributeUv);
        glBindBuffer(GL_ARRAY_BUFFER, VBOs[2]);
        glVertexAttribPointer(attributeUv, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    }

    GLint attributeColor = -1;
    if (numberOfColors > 0) {
        attributeColor = glGetAttribLocation(shaderProg, "color");
        glEnableVertexAttribArray(attributeColor);
        glBindBuffer(GL_ARRAY_BUFFER, VBOs[3]);
        glVertexAttribPointer(attributeColor, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    }

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, VBOs[4]);
    glDrawElements(GL_TRIANGLES, numberOfIndices, GL_UNSIGNED_INT, nullptr);

    glDisableVertexAttribArray(attributeVert);
    glDisableVertexAttribArray(attributeNorm);

    if (numberOfTexCoords > 0) {
        glDisableVertexAttribArray(attributeUv);
    }
    if (numberOfColors > 0) {
        glDisableVertexAttribArray(attributeColor);
    }

    if (textureFromImage) {
        for (int tex = 0; tex < numberOfTextures; tex++) {
            glActiveTexture(GL_TEXTURE2 + tex);
            glDisable(GL_TEXTURE_2D);
        }
    }
}

std::array<float, 16> MyGLGeometryViewer::getMVMatrix() const {
    const glm::mat4 MV = view * model;
    std::array<float, 16> fMV;
    for (int col = 0; col < 4; col++) {
        for (int row = 0; row < 4; row++) {
            const size_t idx = static_cast<size_t>(col) * 4 + static_cast<size_t>(row);
            fMV[idx] = MV[col][row];
        }
    }
    return fMV;
}

void MyGLGeometryViewer::loadVBOs(const std::array<GLuint, 5> &VBOs, const Mesh &scene) {
    const auto &pointCloud = scene.getPointCloud();
    const auto &normalVector = scene.getNormalVector();
    const auto &texCoords = scene.getTextureCoords();
    const auto &colors = scene.getColors();
    const auto &indices = scene.getIndices();

    glBindBuffer(GL_ARRAY_BUFFER, VBOs[0]);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(pointCloud.size() * sizeof(float)), pointCloud.data(),
                 GL_DYNAMIC_DRAW);

    glBindBuffer(GL_ARRAY_BUFFER, VBOs[1]);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(normalVector.size() * sizeof(float)), normalVector.data(),
                 GL_DYNAMIC_DRAW);

    if (!texCoords.empty()) {
        glBindBuffer(GL_ARRAY_BUFFER, VBOs[2]);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(texCoords.size() * sizeof(float)), texCoords.data(),
                     GL_DYNAMIC_DRAW);
    }

    if (!colors.empty()) {
        glBindBuffer(GL_ARRAY_BUFFER, VBOs[3]);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(colors.size() * sizeof(float)), colors.data(),
                     GL_DYNAMIC_DRAW);
    }

    if (!indices.empty()) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, VBOs[4]);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(indices.size() * sizeof(int)), indices.data(),
                     GL_DYNAMIC_DRAW);
    }
}
