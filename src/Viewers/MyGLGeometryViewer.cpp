#include "Viewers/MyGLGeometryViewer.h"

#include <algorithm>
#include <concepts>
#include <format>
#include <mdspan>
#include <ranges>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace {

auto makeBiasMatrix() {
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

template <typename T>
concept UniformValue = std::same_as<T, int> || std::same_as<T, bool> || std::same_as<T, float> ||
                       std::same_as<T, glm::vec2> || std::same_as<T, glm::vec3> || std::same_as<T, glm::vec4> ||
                       std::same_as<T, glm::mat3> || std::same_as<T, glm::mat4>;

void setUniformValue(GLint location, const UniformValue auto &value) {
    using T = std::remove_cvref_t<decltype(value)>;
    if constexpr (std::same_as<T, int>) {
        glUniform1i(location, value);
    } else if constexpr (std::same_as<T, bool>) {
        glUniform1i(location, value ? 1 : 0);
    } else if constexpr (std::same_as<T, float>) {
        glUniform1f(location, value);
    } else if constexpr (std::same_as<T, glm::vec2>) {
        glUniform2f(location, value.x, value.y);
    } else if constexpr (std::same_as<T, glm::vec3>) {
        glUniform3f(location, value.x, value.y, value.z);
    } else if constexpr (std::same_as<T, glm::vec4>) {
        glUniform4f(location, value.x, value.y, value.z, value.w);
    } else if constexpr (std::same_as<T, glm::mat3>) {
        glUniformMatrix3fv(location, 1, GL_FALSE, &value[0][0]);
    } else if constexpr (std::same_as<T, glm::mat4>) {
        glUniformMatrix4fv(location, 1, GL_FALSE, &value[0][0]);
    }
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
    const auto setUniform = [prog = shaderProg](const char *name, const auto &value) {
        setUniformValue(glGetUniformLocation(prog, name), value);
    };

    setUniform("vertexMap", 8);
    setUniform("normalMap", 9);
    setUniform("colorMap", 10);

    if (shadowParams.useHardShadowMap) {
        setUniform("hardShadowMap", 11);
        setUniform("shadowIntensityMap", 11);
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
    constexpr std::array ambient{0.1f, 0.1f, 0.1f, 1.0f};
    constexpr std::array diffuse{0.9f, 0.9f, 0.9f, 1.0f};
    constexpr std::array specular{1.0f, 1.0f, 1.0f, 1.0f};
    constexpr std::array position{10.0f, 40.0f, 0.0f, 1.0f};

    constexpr std::array specularity{1.0f, 1.0f, 1.0f, 1.0f};
    constexpr GLint shininess = 60;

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
    const auto setUniform = [prog = shaderProg](const char *name, const auto &value) {
        setUniformValue(glGetUniformLocation(prog, name), value);
    };

    setUniform("zNear", static_cast<GLint>(zNear));
    setUniform("zFar", static_cast<GLint>(zFar));
    setUniform("fov", fov);
}

void MyGLGeometryViewer::configureMoments(const ShadowParams &shadowParams) {
    const auto setUniform = [prog = shaderProg](const char *name, const auto &value) {
        setUniformValue(glGetUniformLocation(prog, name), value);
    };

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

    setUniform("VSM", shadowParams.VSM);
    setUniform("MSM", shadowParams.MSM);

    setUniform("SAVSM", shadowParams.SAVSM);
    setUniform("VSSM", shadowParams.VSSM);
    setUniform("MSSM", shadowParams.MSSM);

    if (shadowParams.MSM) {
        setUniform("tQuantization", glm::vec4(0.0359558848f, 0.0f, 0.0f, 0.0f));
        setUniform("mQuantization", mQuantization);
        setUniform("mQuantizationInverse", mQuantizationInverse);
    }

    if (shadowParams.MSSM) {
        setUniform("momentTranslationVector", glm::vec4(0.0359558848f, 0.0f, 0.0f, 0.0f));
        setUniform("momentRotationMatrix", mQuantization);
        setUniform("momentInverseRotationMatrix", mQuantizationInverse);
    }
}

void MyGLGeometryViewer::configurePhong(const glm::vec3 &lightPosition, const glm::vec3 &cameraPosition) {
    const auto setUniform = [prog = shaderProg](const char *name, const auto &value) {
        setUniformValue(glGetUniformLocation(prog, name), value);
    };

    const glm::mat4 mvp = projection * view * model;
    const glm::mat4 mv = view * model;

    if (isCameraViewpoint && !hasNormalMatrixBeenSet) {
        normalMatrix = glm::inverseTranspose(glm::mat3(mv));
        hasNormalMatrixBeenSet = true;
    }

    setUniform("fov", fov);
    setUniform("MVP", mvp);
    setUniform("inverseMVP", glm::inverse(mvp));
    setUniform("MV", mv);
    setUniform("normalMatrix", normalMatrix);
    setUniform("lightPosition", lightPosition);
    setUniform("cameraPosition", cameraPosition);
}

void MyGLGeometryViewer::configureShadow(const ShadowParams &shadowParams) {
    const auto setUniform = [prog = shaderProg](const char *name, const auto &value) {
        setUniformValue(glGetUniformLocation(prog, name), value);
    };

    const bool screenSpace = shadowParams.SSPCSS || shadowParams.SSABSS || shadowParams.SSSM || shadowParams.SSRBSSM ||
                             shadowParams.SSEDTSSM;

    const glm::mat4 bias = makeBiasMatrix();
    const glm::mat4 biasedLightMVP = bias * shadowParams.lightMVP;
    setUniform("lightMVP", biasedLightMVP);
    setUniform("lightMV", shadowParams.lightMV);
    setUniform("lightP", shadowParams.lightP);
    const glm::mat4 invLightMVP = glm::inverse(biasedLightMVP);
    setUniform("lightMVPInv", invLightMVP);
    setUniform("inverseLightMVP", invLightMVP);

    if (shadowParams.adaptiveSampling && shadowParams.quadTreeEvaluation) {
        const GLint indexID = glGetUniformLocation(shaderProg, "shadowMapIndices");
        glUniform1iv(indexID, ShadowParams::kQuadTreeCorners, shadowParams.localQuadTreeHash.data());
        const GLint lightMVPsID = glGetUniformLocation(shaderProg, "lightMVPs");
        std::array<glm::mat4, ShadowParams::kQuadTreeCorners> quadTreeLightMVPs{};
        for (auto &&[mvp, hashIndex] : std::views::zip(quadTreeLightMVPs, shadowParams.localQuadTreeHash)) {
            if (hashIndex >= 0 && hashIndex < ShadowParams::kMaxLightSamples) {
                mvp = bias * shadowParams.lightMVPs[static_cast<size_t>(hashIndex)];
            } else {
                mvp = glm::mat4(1.0f);
            }
        }
        glUniformMatrix4fv(lightMVPsID, ShadowParams::kQuadTreeCorners, GL_FALSE, &quadTreeLightMVPs[0][0][0]);
    } else if (shadowParams.monteCarlo || (shadowParams.adaptiveSampling && !shadowParams.quadTreeEvaluation)) {
        const GLint lightMVPTransID = glGetUniformLocation(shaderProg, "lightMVPTrans");
        if (const int sampleCount = std::clamp(shadowParams.numberOfSamples, 0, ShadowParams::kMaxLightSamples);
            sampleCount > 0) {
            const auto count = static_cast<size_t>(sampleCount);
            auto lightTrans = std::views::zip(std::span{shadowParams.lightMVPs}.first(count),
                                              std::span{shadowParams.accFactor}.first(count)) |
                              std::views::transform([&](const auto &sample) {
                                  const auto &[lightMvp, acc] = sample;
                                  const glm::mat4 sampleMVP = bias * lightMvp;
                                  glm::vec4 trans(sampleMVP[3][0], sampleMVP[3][1], sampleMVP[3][2], sampleMVP[3][3]);
                                  if (shadowParams.adaptiveSampling) {
                                      trans[3] += acc * 10'000.0f;
                                  }
                                  return trans;
                              }) |
                              std::ranges::to<std::vector>();
            glUniform4fv(lightMVPTransID, sampleCount, &lightTrans[0][0]);
        }
    }

    setUniform("shadowMapWidth", shadowParams.shadowMapWidth);
    setUniform("shadowMapHeight", shadowParams.shadowMapHeight);
    setUniform("windowWidth", shadowParams.windowWidth);
    setUniform("windowHeight", shadowParams.windowHeight);
    setUniform("shadowIntensity", shadowParams.shadowIntensity);

    // Hard shadow mapping uniforms
    setUniform("bilinearPCF", shadowParams.bilinearPCF);
    setUniform("tricubicPCF", shadowParams.tricubicPCF);
    setUniform("ESM", shadowParams.ESM);
    setUniform("EVSM", shadowParams.EVSM);
    setUniform("naive", shadowParams.naive);
    setUniform("kernelOrder", shadowParams.kernelOrder);
    setUniform("penumbraSize", shadowParams.penumbraSize);

    // Soft shadow mapping uniforms
    setUniform("numberOfSamples", shadowParams.numberOfSamples);
    setUniform("blockerSearchSize", shadowParams.blockerSearchSize - (screenSpace ? 1 : 0));
    setUniform("kernelSize", shadowParams.kernelSize);
    setUniform("lightSourceRadius", shadowParams.lightSourceRadius);

    if (shadowParams.SSSM) {
        setUniform("blockerThreshold", shadowParams.blockerThreshold);
        setUniform("filterThreshold", static_cast<GLint>(shadowParams.filterThreshold));
    } else if (shadowParams.RBSSM || shadowParams.SSRBSSM || shadowParams.revectorizationBasedAdaptiveSampling ||
               shadowParams.EDTSSM || shadowParams.SSEDTSSM) {
        setUniform("maxSearch", shadowParams.maxSearch);
        setUniform("depthThreshold", shadowParams.depthThreshold);
        setUniform("shadowMapStep", glm::vec2(1.0f / static_cast<float>(shadowParams.shadowMapWidth),
                                              1.0f / static_cast<float>(shadowParams.shadowMapHeight)));
        setUniform("currentShadowMapSample", shadowParams.currentShadowMapSample);
        setUniform("quadTreeLevel", shadowParams.quadTreeLevel);
        setUniform("RPCF", shadowParams.RPCF);
    }

    setUniform("SAT", shadowParams.SAT);
    setUniform("monteCarlo", shadowParams.monteCarlo);
    setUniform("adaptiveSampling", shadowParams.adaptiveSampling);
    setUniform("adaptiveSamplingLowerAccuracy", shadowParams.adaptiveSamplingLowerAccuracy);
    setUniform("PCSS", shadowParams.PCSS);
    setUniform("ESSM", shadowParams.ESSM);
    setUniform("SSPCSS", shadowParams.SSPCSS);
    setUniform("SSABSS", shadowParams.SSABSS);
    setUniform("SSSM", shadowParams.SSSM);
    setUniform("SSRBSSM", shadowParams.SSRBSSM);
    setUniform("SSEDTSSM", shadowParams.SSEDTSSM);

    configureMoments(shadowParams);
    setUniform("shadowMap", 0);

    if (shadowParams.renderFromGBuffer) {
        setUniform("vertexMap", 8);
        setUniform("normalMap", 9);
        setUniform("colorMap", 10);

        if (shadowParams.useSoftShadowMap) {
            setUniform("softShadowMap", 1);
            setUniform("shadowIntensityMap", 1);
        } else if (screenSpace && (shadowParams.useHardShadowMap || shadowParams.usePartialAverageBlockerDepthMap)) {
            setUniform("hardShadowMap", 1);
        } else if (shadowParams.SAVSM || shadowParams.VSSM || shadowParams.ESSM || shadowParams.MSSM) {
            setUniform("SATShadowMap", 1);
        }
    }

    if (shadowParams.useHierarchicalShadowMap) {
        setUniform("hierarchicalShadowMap", 11);
    } else if (shadowParams.monteCarlo || shadowParams.adaptiveSampling) {
        setUniform("shadowMapArray", 11);
    }

    if (shadowParams.revectorizationBasedQuadTreeEvaluation) {
        setUniform("discontinuityMapArray", 12);
        setUniform("visibilityMap", 13);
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
    const auto setUniform = [prog = shaderProg](const char *name, const auto &value) {
        setUniformValue(glGetUniformLocation(prog, name), value);
    };

    const glm::mat4 bias = makeBiasMatrix();
    const glm::mat4 biasedLightMVP = bias * shadowParams.lightMVP;
    const glm::mat4 inverseMVP = glm::inverse(biasedLightMVP);

    setUniform("width", imageWidth);
    setUniform("height", imageHeight);
    setUniform("shadowMapWidth", shadowParams.shadowMapWidth);
    setUniform("shadowMapHeight", shadowParams.shadowMapHeight);
    setUniform("shadowMapStep", glm::vec2(1.0f / static_cast<float>(shadowParams.shadowMapWidth),
                                          1.0f / static_cast<float>(shadowParams.shadowMapHeight)));
    setUniform("maxSearch", shadowParams.maxSearch);
    setUniform("depthThreshold", shadowParams.depthThreshold);
    setUniform("shadowIntensity", shadowParams.shadowIntensity);
    setUniform("lightMVP", biasedLightMVP);
    setUniform("inverseLightMVP", inverseMVP);
    setUniform("kernelOrder", shadowParams.kernelOrder);
    setUniform("penumbraSize", shadowParams.penumbraSize);

    setUniform("RSMSS", shadowParams.RSMSS);
    setUniform("SMSR", shadowParams.SMSR);
    setUniform("RPCFPlusSMSR", shadowParams.RPCFPlusSMSR);
    setUniform("RPCFPlusRSMSS", shadowParams.RPCFPlusRSMSS);
    setUniform("EDTSM", shadowParams.EDTSM);
    setUniform("shadowMap", 7);

    glActiveTexture(GL_TEXTURE7);
    glBindTexture(GL_TEXTURE_2D, shadowParams.shadowMap);
    glGenerateMipmap(GL_TEXTURE_2D);

    glActiveTexture(GL_TEXTURE7);
    glDisable(GL_TEXTURE_2D);
}

void MyGLGeometryViewer::drawPlane(float x, [[maybe_unused]] float y, float z) {
    glBegin(GL_QUADS);
    glVertex3f(-x, 0.0f, -z);
    glVertex3f(+x, 0.0f, -z);
    glVertex3f(+x, 0.0f, +z);
    glVertex3f(-x, 0.0f, +z);
    glEnd();
}

void MyGLGeometryViewer::drawMesh(std::span<const GLuint, 5> VBOs, const Mesh &mesh,
                                  std::span<const GLuint, 4> textures) {
    const auto setUniform = [prog = shaderProg](const char *name, const auto &value) {
        setUniformValue(glGetUniformLocation(prog, name), value);
    };

    const int numberOfIndices = mesh.getIndicesSize();
    const int numberOfTexCoords = mesh.getTextureCoordsSize();
    const int numberOfColors = mesh.getColorsSize();
    const bool textureFromImage = mesh.textureFromImage();
    const int numberOfTextures = std::min(mesh.getNumberOfTextures(), static_cast<int>(textures.size()));

    setUniform("useTextureForColoring", textureFromImage);
    setUniform("useMeshColor", numberOfColors > 0);

    if (textureFromImage) {
        for (int tex = 0; tex < numberOfTextures; tex++) {
            const std::string textureName = std::format("texture{}", tex);
            setUniform(textureName.c_str(), 2 + tex);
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
    std::array<float, 16> fMV{};
    const std::mdspan<float, std::extents<size_t, 4, 4>> out(fMV.data());
    for (const auto [col, row] : std::views::cartesian_product(std::views::iota(0, 4), std::views::iota(0, 4))) {
        out[static_cast<size_t>(col), static_cast<size_t>(row)] = MV[col][row];
    }
    return fMV;
}

void MyGLGeometryViewer::loadVBOs(std::span<const GLuint, 5> VBOs, const Mesh &scene) {
    const auto &pointCloud = scene.getPointCloud();
    const auto &normalVector = scene.getNormalVector();
    const auto &texCoords = scene.getTextureCoords();
    const auto &colors = scene.getColors();
    const auto &indices = scene.getIndices();

    auto uploadBuffer = [](GLenum target, GLuint vbo, const auto &buffer) static {
        const auto bytes = std::as_bytes(std::span{buffer});
        glBindBuffer(target, vbo);
        glBufferData(target, static_cast<GLsizeiptr>(bytes.size()), bytes.data(), GL_DYNAMIC_DRAW);
    };

    uploadBuffer(GL_ARRAY_BUFFER, VBOs[0], pointCloud);
    uploadBuffer(GL_ARRAY_BUFFER, VBOs[1], normalVector);

    if (!texCoords.empty()) {
        uploadBuffer(GL_ARRAY_BUFFER, VBOs[2], texCoords);
    }

    if (!colors.empty()) {
        uploadBuffer(GL_ARRAY_BUFFER, VBOs[3], colors);
    }

    if (!indices.empty()) {
        uploadBuffer(GL_ELEMENT_ARRAY_BUFFER, VBOs[4], indices);
    }
}
