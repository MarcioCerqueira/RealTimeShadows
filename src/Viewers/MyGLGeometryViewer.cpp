#include "Viewers/MyGLGeometryViewer.h"
#include <algorithm>
#include <vector>

MyGLGeometryViewer::MyGLGeometryViewer() {
    fov = 45.f;
    zNear = 1.0f;
    zFar = 1000.0f;
    normalMatrix = glm::mat3(1.0);
    hasNormalMatrixBeenSet = false;
}

void MyGLGeometryViewer::configureAmbient(int windowWidth, int windowHeight) {
    projection = glm::perspective(fov, (GLfloat)windowWidth / windowHeight, zNear, zFar);
    view = glm::lookAt(eye, look, up);
    model = glm::mat4(1.0f);

    glDisable(GL_LIGHTING);
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
}

void MyGLGeometryViewer::configureGBuffer(const ShadowParams &shadowParams) {
    GLuint vertexMap = glGetUniformLocation(shaderProg, "vertexMap");
    glUniform1i(vertexMap, 8);
    GLuint normalMap = glGetUniformLocation(shaderProg, "normalMap");
    glUniform1i(normalMap, 9);
    GLuint colorMap = glGetUniformLocation(shaderProg, "colorMap");
    glUniform1i(colorMap, 10);

    if (shadowParams.useHardShadowMap) {
        GLuint hardShadowMap = glGetUniformLocation(shaderProg, "hardShadowMap");
        glUniform1i(hardShadowMap, 11);
        GLuint shadowIntensityMap = glGetUniformLocation(shaderProg, "shadowIntensityMap");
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
    GLfloat ambient[4] = {0.1f, 0.1f, 0.1f, 1.0f};
    GLfloat diffuse[4] = {0.9f, 0.9f, 0.9f, 1.0f};
    GLfloat specular[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    GLfloat position[4] = {10.0f, 40.0f, 0.0f, 1.0f};

    GLfloat specularity[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    GLint shininess = 60;

    glClearColor(0.0, 0, 0, 1);

    glShadeModel(GL_SMOOTH);

    glMaterialfv(GL_FRONT, GL_SPECULAR, specularity);
    glMateriali(GL_FRONT, GL_SHININESS, shininess);

    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, ambient);

    glLightfv(GL_LIGHT0, GL_AMBIENT, ambient);
    glLightfv(GL_LIGHT0, GL_DIFFUSE, diffuse);
    glLightfv(GL_LIGHT0, GL_SPECULAR, specular);
    glLightfv(GL_LIGHT0, GL_POSITION, position);

    glEnable(GL_COLOR_MATERIAL);
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_DEPTH_TEST);
}

void MyGLGeometryViewer::configureLinearization() {
    GLuint zNearID = glGetUniformLocation(shaderProg, "zNear");
    glUniform1i(zNearID, (GLint)zNear);
    GLuint zFarID = glGetUniformLocation(shaderProg, "zFar");
    glUniform1i(zFarID, (GLint)zFar);
    GLuint fovID = glGetUniformLocation(shaderProg, "fov");
    glUniform1f(fovID, fov);
}

void MyGLGeometryViewer::configureMoments(const ShadowParams &shadowParams) {
    glm::mat4 mQuantization, mQuantizationInverse;

    mQuantization[0][0] = -2.07224649;
    mQuantization[0][1] = 32.2370378;
    mQuantization[0][2] = -68.5710746;
    mQuantization[0][3] = 39.3703274;
    mQuantization[1][0] = 13.7948857;
    mQuantization[1][1] = -59.4683976;
    mQuantization[1][2] = 82.035975;
    mQuantization[1][3] = -35.3649032;
    mQuantization[2][0] = 0.105877704;
    mQuantization[2][1] = -1.90774663;
    mQuantization[2][2] = 9.34965551;
    mQuantization[2][3] = -6.65434907;
    mQuantization[3][0] = 9.79240621;
    mQuantization[3][1] = -33.76521106;
    mQuantization[3][2] = 47.9456097;
    mQuantization[3][3] = -23.9728048;

    mQuantization = glm::transpose(mQuantization);
    mQuantizationInverse = glm::inverse(mQuantization);

    GLuint shadowMapVSMID = glGetUniformLocation(shaderProg, "VSM");
    glUniform1i(shadowMapVSMID, shadowParams.VSM);
    GLuint shadowMapMSMID = glGetUniformLocation(shaderProg, "MSM");
    glUniform1i(shadowMapMSMID, shadowParams.MSM);

    GLuint shadowMapSAVSMID = glGetUniformLocation(shaderProg, "SAVSM");
    glUniform1i(shadowMapSAVSMID, shadowParams.SAVSM);
    GLuint shadowMapVSSMID = glGetUniformLocation(shaderProg, "VSSM");
    glUniform1i(shadowMapVSSMID, shadowParams.VSSM);
    GLuint shadowMapMSSMID = glGetUniformLocation(shaderProg, "MSSM");
    glUniform1i(shadowMapMSSMID, shadowParams.MSSM);

    if (shadowParams.MSM) {
        GLuint tQuantizationID = glGetUniformLocation(shaderProg, "tQuantization");
        glUniform4f(tQuantizationID, 0.0359558848, 0.0, 0.0, 0.0);
        GLuint mQuantizationID = glGetUniformLocation(shaderProg, "mQuantization");
        glUniformMatrix4fv(mQuantizationID, 1, GL_FALSE, &mQuantization[0][0]);
        GLuint mQuantizationInverseID = glGetUniformLocation(shaderProg, "mQuantizationInverse");
        glUniformMatrix4fv(mQuantizationInverseID, 1, GL_FALSE, &mQuantizationInverse[0][0]);
    }

    if (shadowParams.MSSM) {
        GLuint tQuantizationID = glGetUniformLocation(shaderProg, "momentTranslationVector");
        glUniform4f(tQuantizationID, 0.0359558848, 0.0, 0.0, 0.0);
        GLuint mQuantizationID = glGetUniformLocation(shaderProg, "momentRotationMatrix");
        glUniformMatrix4fv(mQuantizationID, 1, GL_FALSE, &mQuantization[0][0]);
        GLuint mQuantizationInverseID = glGetUniformLocation(shaderProg, "momentInverseRotationMatrix");
        glUniformMatrix4fv(mQuantizationInverseID, 1, GL_FALSE, &mQuantizationInverse[0][0]);
    }
}

void MyGLGeometryViewer::configurePhong(glm::vec3 lightPosition, glm::vec3 cameraPosition) {
    glm::mat4 mvp = projection * view * model;
    glm::mat4 mv = view * model;

    if (isCameraViewpoint && !hasNormalMatrixBeenSet) {
        normalMatrix = glm::inverseTranspose(glm::mat3(mv));
        hasNormalMatrixBeenSet = true;
    }

    GLuint fovID = glGetUniformLocation(shaderProg, "fov");
    glUniform1f(fovID, fov);
    GLuint mvpId = glGetUniformLocation(shaderProg, "MVP");
    glUniformMatrix4fv(mvpId, 1, GL_FALSE, &mvp[0][0]);
    glm::mat4 invMvp = glm::inverse(mvp);
    GLuint inverseMVPID = glGetUniformLocation(shaderProg, "inverseMVP");
    glUniformMatrix4fv(inverseMVPID, 1, GL_FALSE, &invMvp[0][0]);
    GLuint mvId = glGetUniformLocation(shaderProg, "MV");
    glUniformMatrix4fv(mvId, 1, GL_FALSE, &mv[0][0]);
    GLuint nMId = glGetUniformLocation(shaderProg, "normalMatrix");
    glUniformMatrix3fv(nMId, 1, GL_FALSE, &normalMatrix[0][0]);
    GLuint lightId = glGetUniformLocation(shaderProg, "lightPosition");
    glUniform3f(lightId, lightPosition[0], lightPosition[1], lightPosition[2]);
    GLuint cameraLightId = glGetUniformLocation(shaderProg, "cameraPosition");
    glUniform3f(cameraLightId, cameraPosition[0], cameraPosition[1], cameraPosition[2]);
}

void MyGLGeometryViewer::configureShadow(const ShadowParams &shadowParams) {
    bool screenSpace = shadowParams.SSPCSS || shadowParams.SSABSS || shadowParams.SSSM || shadowParams.SSRBSSM ||
                       shadowParams.SSEDTSSM;

    glm::mat4 bias;
    bias[0][0] = 0.5;
    bias[0][1] = 0;
    bias[0][2] = 0;
    bias[0][3] = 0.0;
    bias[1][0] = 0;
    bias[1][1] = 0.5;
    bias[1][2] = 0;
    bias[1][3] = 0.0;
    bias[2][0] = 0;
    bias[2][1] = 0;
    bias[2][2] = 0.5;
    bias[2][3] = 0.0;
    bias[3][0] = 0.5;
    bias[3][1] = 0.5;
    bias[3][2] = 0.5;
    bias[3][3] = 1.0;

    glm::mat4 biasedLightMVP = bias * shadowParams.lightMVP;
    GLuint lightMVPID = glGetUniformLocation(shaderProg, "lightMVP");
    glUniformMatrix4fv(lightMVPID, 1, GL_FALSE, &biasedLightMVP[0][0]);
    GLuint lightMVID = glGetUniformLocation(shaderProg, "lightMV");
    glUniformMatrix4fv(lightMVID, 1, GL_FALSE, &shadowParams.lightMV[0][0]);
    GLuint lightPID = glGetUniformLocation(shaderProg, "lightP");
    glUniformMatrix4fv(lightPID, 1, GL_FALSE, &shadowParams.lightP[0][0]);
    glm::mat4 invLightMVP = glm::inverse(biasedLightMVP);
    GLuint lightMVPInvID = glGetUniformLocation(shaderProg, "lightMVPInv");
    glUniformMatrix4fv(lightMVPInvID, 1, GL_FALSE, &invLightMVP[0][0]);
    GLuint inverseMVPID = glGetUniformLocation(shaderProg, "inverseLightMVP");
    glUniformMatrix4fv(inverseMVPID, 1, GL_FALSE, &invLightMVP[0][0]);

    if (shadowParams.adaptiveSampling && shadowParams.quadTreeEvaluation) {
        GLuint indexID = glGetUniformLocation(shaderProg, "shadowMapIndices");
        glUniform1iv(indexID, 4, shadowParams.localQuadTreeHash);
        GLuint lightMVPsID = glGetUniformLocation(shaderProg, "lightMVPs");
        glm::mat4 quadTreeLightMVPs[4];
        for (int index = 0; index < 4; index++) {
            int hashIndex = shadowParams.localQuadTreeHash[index];
            if (hashIndex >= 0 && hashIndex < 1024) {
                quadTreeLightMVPs[index] = bias * shadowParams.lightMVPs[hashIndex];
            } else {
                quadTreeLightMVPs[index] = glm::mat4(1.0f);
            }
        }
        glUniformMatrix4fv(lightMVPsID, 4, GL_FALSE, &(quadTreeLightMVPs[0])[0][0]);
    } else if (shadowParams.monteCarlo || (shadowParams.adaptiveSampling && !shadowParams.quadTreeEvaluation)) {
        GLuint lightMVPTransID = glGetUniformLocation(shaderProg, "lightMVPTrans");
        int sampleCount = std::max(0, std::min(shadowParams.numberOfSamples, 1024));
        if (sampleCount > 0) {
            std::vector<glm::vec4> lightTrans(sampleCount);
            for (int index = 0; index < sampleCount; index++) {
                glm::mat4 sampleMVP = bias * shadowParams.lightMVPs[index];
                lightTrans[index] = glm::vec4(sampleMVP[3][0], sampleMVP[3][1], sampleMVP[3][2], sampleMVP[3][3]);
                if (shadowParams.adaptiveSampling)
                    lightTrans[index][3] += shadowParams.accFactor[index] * 10000;
            }
            glUniform4fv(lightMVPTransID, sampleCount, &(lightTrans[0])[0]);
        }
    }

    GLuint shadowMapWidthID = glGetUniformLocation(shaderProg, "shadowMapWidth");
    glUniform1i(shadowMapWidthID, shadowParams.shadowMapWidth);
    GLuint shadowMapHeightID = glGetUniformLocation(shaderProg, "shadowMapHeight");
    glUniform1i(shadowMapHeightID, shadowParams.shadowMapHeight);
    GLuint windowWidthID = glGetUniformLocation(shaderProg, "windowWidth");
    glUniform1i(windowWidthID, shadowParams.windowWidth);
    GLuint windowHeightID = glGetUniformLocation(shaderProg, "windowHeight");
    glUniform1i(windowHeightID, shadowParams.windowHeight);
    GLuint shadowIntensityID = glGetUniformLocation(shaderProg, "shadowIntensity");
    glUniform1f(shadowIntensityID, shadowParams.shadowIntensity);

    // Hard shadow mapping uniforms
    GLuint shadowMapBilinearID = glGetUniformLocation(shaderProg, "bilinearPCF");
    glUniform1i(shadowMapBilinearID, shadowParams.bilinearPCF);
    GLuint shadowMapTriCubicID = glGetUniformLocation(shaderProg, "tricubicPCF");
    glUniform1i(shadowMapTriCubicID, shadowParams.tricubicPCF);
    GLuint shadowMapESMID = glGetUniformLocation(shaderProg, "ESM");
    glUniform1i(shadowMapESMID, shadowParams.ESM);
    GLuint shadowMapEVSMID = glGetUniformLocation(shaderProg, "EVSM");
    glUniform1i(shadowMapEVSMID, shadowParams.EVSM);
    GLuint shadowMapNaiveID = glGetUniformLocation(shaderProg, "naive");
    glUniform1i(shadowMapNaiveID, shadowParams.naive);
    GLuint kernelOrderID = glGetUniformLocation(shaderProg, "kernelOrder");
    glUniform1i(kernelOrderID, (int)shadowParams.kernelOrder);
    GLuint penumbraSizeID = glGetUniformLocation(shaderProg, "penumbraSize");
    glUniform1i(penumbraSizeID, shadowParams.penumbraSize);

    // Soft shadow mapping uniforms
    GLuint numberOfSamplesID = glGetUniformLocation(shaderProg, "numberOfSamples");
    glUniform1i(numberOfSamplesID, shadowParams.numberOfSamples);
    GLuint blockerSearchSizeID = glGetUniformLocation(shaderProg, "blockerSearchSize");
    glUniform1i(blockerSearchSizeID, shadowParams.blockerSearchSize - screenSpace);
    GLuint kernelSizeID = glGetUniformLocation(shaderProg, "kernelSize");
    glUniform1i(kernelSizeID, shadowParams.kernelSize);
    GLuint lightSourceRadiusID = glGetUniformLocation(shaderProg, "lightSourceRadius");
    glUniform1i(lightSourceRadiusID, shadowParams.lightSourceRadius);

    if (shadowParams.SSSM) {
        GLuint blockerThresholdID = glGetUniformLocation(shaderProg, "blockerThreshold");
        glUniform1f(blockerThresholdID, shadowParams.blockerThreshold);
        GLuint filterThresholdID = glGetUniformLocation(shaderProg, "filterThreshold");
        glUniform1i(filterThresholdID, (GLint)shadowParams.filterThreshold);
    } else if (shadowParams.RBSSM || shadowParams.SSRBSSM || shadowParams.revectorizationBasedAdaptiveSampling ||
               shadowParams.EDTSSM || shadowParams.SSEDTSSM) {
        GLuint maxSearch = glGetUniformLocation(shaderProg, "maxSearch");
        glUniform1i(maxSearch, shadowParams.maxSearch);
        GLuint depthThreshold = glGetUniformLocation(shaderProg, "depthThreshold");
        glUniform1f(depthThreshold, shadowParams.depthThreshold);
        GLuint shadowMapStep = glGetUniformLocation(shaderProg, "shadowMapStep");
        glUniform2f(shadowMapStep, 1.0 / shadowParams.shadowMapWidth, 1.0 / shadowParams.shadowMapHeight);
        GLuint currentShadowMapSampleID = glGetUniformLocation(shaderProg, "currentShadowMapSample");
        glUniform1i(currentShadowMapSampleID, shadowParams.currentShadowMapSample);
        GLuint quadTreeLevelID = glGetUniformLocation(shaderProg, "quadTreeLevel");
        glUniform1i(quadTreeLevelID, shadowParams.quadTreeLevel);
        GLuint RPCFID = glGetUniformLocation(shaderProg, "RPCF"); // revectorizationBasedAdaptiveSampling
        glUniform1i(RPCFID, shadowParams.RPCF);
    }

    GLuint SATID = glGetUniformLocation(shaderProg, "SAT");
    glUniform1i(SATID, shadowParams.SAT);
    GLuint monteCarloID = glGetUniformLocation(shaderProg, "monteCarlo");
    glUniform1i(monteCarloID, shadowParams.monteCarlo);
    GLuint adaptiveSamplingID = glGetUniformLocation(shaderProg, "adaptiveSampling");
    glUniform1i(adaptiveSamplingID, shadowParams.adaptiveSampling);
    GLuint adaptiveSamplingLowerAccuracyID = glGetUniformLocation(shaderProg, "adaptiveSamplingLowerAccuracy");
    glUniform1i(adaptiveSamplingLowerAccuracyID, shadowParams.adaptiveSamplingLowerAccuracy);
    GLuint PCSSID = glGetUniformLocation(shaderProg, "PCSS");
    glUniform1i(PCSSID, shadowParams.PCSS);
    GLuint ESSMID = glGetUniformLocation(shaderProg, "ESSM");
    glUniform1i(ESSMID, shadowParams.ESSM);
    GLuint SSPCSSID = glGetUniformLocation(shaderProg, "SSPCSS");
    glUniform1i(SSPCSSID, shadowParams.SSPCSS);
    GLuint SSABSSID = glGetUniformLocation(shaderProg, "SSABSS");
    glUniform1i(SSABSSID, shadowParams.SSABSS);
    GLuint SSSMID = glGetUniformLocation(shaderProg, "SSSM");
    glUniform1i(SSSMID, shadowParams.SSSM);
    GLuint SSRBSSMID = glGetUniformLocation(shaderProg, "SSRBSSM");
    glUniform1i(SSRBSSMID, shadowParams.SSRBSSM);
    GLuint SSEDTSSMID = glGetUniformLocation(shaderProg, "SSEDTSSM");
    glUniform1i(SSEDTSSMID, shadowParams.SSEDTSSM);

    configureMoments(shadowParams);
    GLuint shadowMap = glGetUniformLocation(shaderProg, "shadowMap");
    glUniform1i(shadowMap, 0);

    if (shadowParams.renderFromGBuffer) {
        GLuint vertexMap = glGetUniformLocation(shaderProg, "vertexMap");
        glUniform1i(vertexMap, 8);
        GLuint normalMap = glGetUniformLocation(shaderProg, "normalMap");
        glUniform1i(normalMap, 9);
        GLuint colorMap = glGetUniformLocation(shaderProg, "colorMap");
        glUniform1i(colorMap, 10);

        if (shadowParams.useSoftShadowMap) {
            GLuint accumulationMap = glGetUniformLocation(shaderProg, "softShadowMap");
            glUniform1i(accumulationMap, 1);
            GLuint shadowIntensityMap = glGetUniformLocation(shaderProg, "shadowIntensityMap");
            glUniform1i(shadowIntensityMap, 1);
        } else if (screenSpace && (shadowParams.useHardShadowMap || shadowParams.usePartialAverageBlockerDepthMap)) {
            GLuint hardShadowMap = glGetUniformLocation(shaderProg, "hardShadowMap");
            glUniform1i(hardShadowMap, 1);
        } else if (shadowParams.SAVSM || shadowParams.VSSM || shadowParams.ESSM || shadowParams.MSSM) {
            GLuint SATShadowMap = glGetUniformLocation(shaderProg, "SATShadowMap");
            glUniform1i(SATShadowMap, 1);
        }
    }

    if (shadowParams.useHierarchicalShadowMap) {
        GLuint hierarchicalShadowMap = glGetUniformLocation(shaderProg, "hierarchicalShadowMap");
        glUniform1i(hierarchicalShadowMap, 11);
    } else if (shadowParams.monteCarlo || shadowParams.adaptiveSampling) {
        GLuint shadowMapArray = glGetUniformLocation(shaderProg, "shadowMapArray");
        glUniform1i(shadowMapArray, 11);
    }

    if (shadowParams.revectorizationBasedQuadTreeEvaluation) {
        GLuint discontinuityMapArray = glGetUniformLocation(shaderProg, "discontinuityMapArray");
        glUniform1i(discontinuityMapArray, 12);
        GLuint visibilityMap = glGetUniformLocation(shaderProg, "visibilityMap");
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
    glm::mat4 bias;
    bias[0][0] = 0.5;
    bias[0][1] = 0;
    bias[0][2] = 0;
    bias[0][3] = 0.0;
    bias[1][0] = 0;
    bias[1][1] = 0.5;
    bias[1][2] = 0;
    bias[1][3] = 0.0;
    bias[2][0] = 0;
    bias[2][1] = 0;
    bias[2][2] = 0.5;
    bias[2][3] = 0.0;
    bias[3][0] = 0.5;
    bias[3][1] = 0.5;
    bias[3][2] = 0.5;
    bias[3][3] = 1.0;

    glm::mat4 biasedLightMVP = bias * shadowParams.lightMVP;
    glm::mat4 inverseMVP = glm::inverse(biasedLightMVP);

    GLuint width = glGetUniformLocation(shaderProg, "width");
    glUniform1i(width, imageWidth);
    GLuint height = glGetUniformLocation(shaderProg, "height");
    glUniform1i(height, imageHeight);
    GLuint shadowMapWidth = glGetUniformLocation(shaderProg, "shadowMapWidth");
    glUniform1i(shadowMapWidth, shadowParams.shadowMapWidth);
    GLuint shadowMapHeight = glGetUniformLocation(shaderProg, "shadowMapHeight");
    glUniform1i(shadowMapHeight, shadowParams.shadowMapHeight);
    GLuint shadowMapStep = glGetUniformLocation(shaderProg, "shadowMapStep");
    glUniform2f(shadowMapStep, 1.0 / shadowParams.shadowMapWidth, 1.0 / shadowParams.shadowMapHeight);
    GLuint maxSearch = glGetUniformLocation(shaderProg, "maxSearch");
    glUniform1i(maxSearch, shadowParams.maxSearch);
    GLuint depthThreshold = glGetUniformLocation(shaderProg, "depthThreshold");
    glUniform1f(depthThreshold, shadowParams.depthThreshold);
    GLuint shadowIntensityID = glGetUniformLocation(shaderProg, "shadowIntensity");
    glUniform1f(shadowIntensityID, shadowParams.shadowIntensity);
    GLuint lightMVPID = glGetUniformLocation(shaderProg, "lightMVP");
    glUniformMatrix4fv(lightMVPID, 1, GL_FALSE, &biasedLightMVP[0][0]);
    GLuint inverseLightMVPID = glGetUniformLocation(shaderProg, "inverseLightMVP");
    glUniformMatrix4fv(inverseLightMVPID, 1, GL_FALSE, &inverseMVP[0][0]);
    GLuint kernelOrderID = glGetUniformLocation(shaderProg, "kernelOrder");
    glUniform1i(kernelOrderID, (int)shadowParams.kernelOrder);
    GLuint penumbraSizeID = glGetUniformLocation(shaderProg, "penumbraSize");
    glUniform1i(penumbraSizeID, shadowParams.penumbraSize);

    GLuint RSMSSID = glGetUniformLocation(shaderProg, "RSMSS");
    glUniform1i(RSMSSID, shadowParams.RSMSS);
    GLuint SMSRID = glGetUniformLocation(shaderProg, "SMSR");
    glUniform1i(SMSRID, shadowParams.SMSR);
    GLuint RPCFID = glGetUniformLocation(shaderProg, "RPCFPlusSMSR");
    glUniform1i(RPCFID, shadowParams.RPCFPlusSMSR);
    GLuint RPCFSubCoordID = glGetUniformLocation(shaderProg, "RPCFPlusRSMSS");
    glUniform1i(RPCFSubCoordID, shadowParams.RPCFPlusRSMSS);
    GLuint EDTSMID = glGetUniformLocation(shaderProg, "EDTSM");
    glUniform1i(EDTSMID, shadowParams.EDTSM);
    GLuint shadowID = glGetUniformLocation(shaderProg, "shadowMap");
    glUniform1i(shadowID, 7);

    glActiveTexture(GL_TEXTURE7);
    glBindTexture(GL_TEXTURE_2D, shadowParams.shadowMap);
    glGenerateMipmap(GL_TEXTURE_2D);

    glActiveTexture(GL_TEXTURE7);
    glDisable(GL_TEXTURE_2D);
}

void MyGLGeometryViewer::drawPlane(float x, float y, float z) {
    glBegin(GL_QUADS);
    glVertex3f(-x, 0.0, -z);
    glVertex3f(+x, 0.0, -z);
    glVertex3f(+x, 0.0, +z);
    glVertex3f(-x, 0.0, +z);
    glEnd();
}

void MyGLGeometryViewer::drawMesh(GLuint *VBOs, int numberOfIndices, int numberOfTexCoords, int numberOfColors,
                                  bool textureFromImage, GLuint *texture, int numberOfTextures) {
    GLuint textureFromImageID = glGetUniformLocation(shaderProg, "useTextureForColoring");
    glUniform1i(textureFromImageID, (int)textureFromImage);

    GLuint colorID = glGetUniformLocation(shaderProg, "useMeshColor");
    glUniform1i(colorID, numberOfColors > 0 ? 1 : 0);

    if (textureFromImage) {
        char textureName[50];
        for (int tex = 0; tex < numberOfTextures; tex++) {
            sprintf(textureName, "texture%d", tex);
            GLint textureID = glGetUniformLocation(shaderProg, textureName);
            glUniform1i(textureID, 2 + tex);
            glActiveTexture(GL_TEXTURE2 + tex);
            glBindTexture(GL_TEXTURE_2D, texture[tex]);
        }
    }

    GLint attribute_vert = glGetAttribLocation(shaderProg, "vertex");
    glEnableVertexAttribArray(attribute_vert);
    glBindBuffer(GL_ARRAY_BUFFER, VBOs[0]);
    glVertexAttribPointer(attribute_vert, 3, GL_FLOAT, GL_FALSE, 0, 0);

    GLint attribute_norm = glGetAttribLocation(shaderProg, "normal");
    glEnableVertexAttribArray(attribute_norm);
    glBindBuffer(GL_ARRAY_BUFFER, VBOs[1]);
    glVertexAttribPointer(attribute_norm, 3, GL_FLOAT, GL_TRUE, 0, 0);

    GLint attribute_uv = -1;
    if (numberOfTexCoords > 0) {
        attribute_uv = glGetAttribLocation(shaderProg, "uv");
        glEnableVertexAttribArray(attribute_uv);
        glBindBuffer(GL_ARRAY_BUFFER, VBOs[2]);
        glVertexAttribPointer(attribute_uv, 3, GL_FLOAT, GL_FALSE, 0, 0);
    }

    GLint attribute_color = -1;
    if (numberOfColors > 0) {
        attribute_color = glGetAttribLocation(shaderProg, "color");
        glEnableVertexAttribArray(attribute_color);
        glBindBuffer(GL_ARRAY_BUFFER, VBOs[3]);
        glVertexAttribPointer(attribute_color, 3, GL_FLOAT, GL_FALSE, 0, 0);
    }

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, VBOs[4]);
    glDrawElements(GL_TRIANGLES, numberOfIndices, GL_UNSIGNED_INT, 0);

    glDisableVertexAttribArray(attribute_vert);
    glDisableVertexAttribArray(attribute_norm);

    if (numberOfTexCoords > 0)
        glDisableVertexAttribArray(attribute_uv);
    if (numberOfColors > 0)
        glDisableVertexAttribArray(attribute_color);

    if (textureFromImage) {
        for (int tex = 0; tex < numberOfTextures; tex++) {
            glActiveTexture(GL_TEXTURE2 + tex);
            glDisable(GL_TEXTURE_2D);
        }
    }
}

float *MyGLGeometryViewer::getMVMatrix() {
    glm::mat4 MV = view * model;
    static float fMV[16];
    fMV[0] = MV[0][0];
    fMV[1] = MV[0][1];
    fMV[2] = MV[0][2];
    fMV[3] = MV[0][3];
    fMV[4] = MV[1][0];
    fMV[5] = MV[1][1];
    fMV[6] = MV[1][2];
    fMV[7] = MV[1][3];
    fMV[8] = MV[2][0];
    fMV[9] = MV[2][1];
    fMV[10] = MV[2][2];
    fMV[11] = MV[2][3];
    fMV[12] = MV[3][0];
    fMV[13] = MV[3][1];
    fMV[14] = MV[3][2];
    fMV[15] = MV[3][3];
    return fMV;
}

void MyGLGeometryViewer::loadVBOs(GLuint *VBOs, Mesh *scene) {
    glBindBuffer(GL_ARRAY_BUFFER, VBOs[0]);
    glBufferData(GL_ARRAY_BUFFER, scene->getPointCloudSize() * sizeof(float), scene->getPointCloud(), GL_DYNAMIC_DRAW);

    glBindBuffer(GL_ARRAY_BUFFER, VBOs[1]);
    glBufferData(GL_ARRAY_BUFFER, scene->getPointCloudSize() * sizeof(float), scene->getNormalVector(),
                 GL_DYNAMIC_DRAW);

    if (scene->getTextureCoordsSize() > 0) {
        glBindBuffer(GL_ARRAY_BUFFER, VBOs[2]);
        glBufferData(GL_ARRAY_BUFFER, scene->getTextureCoordsSize() * sizeof(float), scene->getTextureCoords(),
                     GL_DYNAMIC_DRAW);
    }

    if (scene->getColorsSize() > 0) {
        glBindBuffer(GL_ARRAY_BUFFER, VBOs[3]);
        glBufferData(GL_ARRAY_BUFFER, scene->getColorsSize() * sizeof(float), scene->getColors(), GL_DYNAMIC_DRAW);
    }

    if (scene->getIndicesSize() > 0) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, VBOs[4]);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, scene->getIndicesSize() * sizeof(int), scene->getIndices(),
                     GL_DYNAMIC_DRAW);
    }
}
