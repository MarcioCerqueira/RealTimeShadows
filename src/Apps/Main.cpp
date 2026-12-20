#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <stdexcept>
#include <GL/glew.h>
#include <GL/glut.h>
#include "Apps/AppUtils.h"
#include "Apps/AppContext.h"
#include "Apps/ShadowVolumesRenderer.h"
#include "Apps/HardShadowRenderer.h"
#include "Apps/SoftShadowRenderer.h"

#ifdef _WIN32
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}
#endif

namespace {

AppOptions g_appOptions;
OffscreenTarget g_offscreenTarget;
bool g_offscreenDone = false;
int g_offscreenExitCode = 0;

AppContext g_ctx;
ShadowVolumesRenderer g_shadowVolumesRenderer;
HardShadowRenderer g_hardShadowRenderer;
SoftShadowRenderer g_softShadowRenderer;

ShadowCategory g_activeCategory = ShadowCategory::HardShadowMapping;

// FPS counter
int g_frameCount = 0;
float g_fps = 0.0f;
int g_currentTime = 0;
int g_previousTime = 0;

// Interactive controls
bool g_translationOn = false;
bool g_lightTranslationOn = false;
bool g_rotationOn = false;
bool g_cameraOn = false;
bool g_shadowIntensityOn = false;
bool g_changeKernelSizeOn = false;
bool g_changePenumbraSizeOn = false;
bool g_changeBlockerSearchSizeOn = false;

void printValidTechniques() {
    fprintf(stderr, "Valid techniques:\n"
                    "  Shadow Volumes:      HardShadow (alias: ShadowVolumes)\n"
                    "  Hard Shadow Mapping: TraditionalSM, BilinearPCF, TricubicPCF, VSM, ESM, EVSM, MSM,\n"
                    "                       ConservativeSMSR, NonConservativeSMSR, RSMSS, RPCFPlusSMSR,\n"
                    "                       RPCFPlusRSMSS, EDTSM\n"
                    "  Soft Shadow Mapping: PCSS, SAVSM, VSSM, ESSM, MSSM, RBSSM, EDTSSM,\n"
                    "                       SSPCSS, SSABSS, SSSM, SSRBSSM, SSEDTSSM,\n"
                    "                       MonteCarlo, AdaptiveSampling, RBAdaptiveSampling\n");
}

void activateShadowVolumes() {
    g_ctx.resetAllShadowParams();
    g_activeCategory = ShadowCategory::ShadowVolumes;
}

void activateHardShadow(HardShadowTechnique technique) {
    g_hardShadowRenderer.selectTechnique(g_ctx, technique);
    g_activeCategory = ShadowCategory::HardShadowMapping;
}

void activateSoftShadow(SoftShadowTechnique technique) {
    g_softShadowRenderer.selectTechnique(g_ctx, technique);
    g_activeCategory = ShadowCategory::SoftShadowMapping;
}

bool selectTechniqueByName(const char *name) {
    if (name == nullptr) {
        activateHardShadow(HardShadowTechnique::TraditionalSM);
        return true;
    }

    // Shadow volumes
    if (equalsIgnoreCase(name, "HardShadow") || equalsIgnoreCase(name, "ShadowVolumes")) {
        activateShadowVolumes();
        return true;
    }

    // Hard shadow mapping
    if (equalsIgnoreCase(name, "TraditionalSM")) {
        activateHardShadow(HardShadowTechnique::TraditionalSM);
        return true;
    }
    if (equalsIgnoreCase(name, "BilinearPCF")) {
        activateHardShadow(HardShadowTechnique::BilinearPCF);
        return true;
    }
    if (equalsIgnoreCase(name, "TricubicPCF")) {
        activateHardShadow(HardShadowTechnique::TricubicPCF);
        return true;
    }
    if (equalsIgnoreCase(name, "VSM")) {
        activateHardShadow(HardShadowTechnique::VSM);
        return true;
    }
    if (equalsIgnoreCase(name, "ESM")) {
        activateHardShadow(HardShadowTechnique::ESM);
        return true;
    }
    if (equalsIgnoreCase(name, "EVSM")) {
        activateHardShadow(HardShadowTechnique::EVSM);
        return true;
    }
    if (equalsIgnoreCase(name, "MSM")) {
        activateHardShadow(HardShadowTechnique::MSM);
        return true;
    }
    if (equalsIgnoreCase(name, "ConservativeSMSR")) {
        activateHardShadow(HardShadowTechnique::ConservativeSMSR);
        return true;
    }
    if (equalsIgnoreCase(name, "NonConservativeSMSR")) {
        activateHardShadow(HardShadowTechnique::NonConservativeSMSR);
        return true;
    }
    if (equalsIgnoreCase(name, "RSMSS")) {
        activateHardShadow(HardShadowTechnique::RSMSS);
        return true;
    }
    if (equalsIgnoreCase(name, "RPCFPlusSMSR")) {
        activateHardShadow(HardShadowTechnique::RPCFPlusSMSR);
        return true;
    }
    if (equalsIgnoreCase(name, "RPCFPlusRSMSS")) {
        activateHardShadow(HardShadowTechnique::RPCFPlusRSMSS);
        return true;
    }
    if (equalsIgnoreCase(name, "EDTSM")) {
#ifdef RTS_HAS_CUDA
        activateHardShadow(HardShadowTechnique::EDTSM);
        return true;
#else
        fprintf(stderr, "ERROR: Technique \"%s\" requires CUDA Toolkit (build with nvcc enabled).\n", name);
        return false;
#endif
    }

    // Soft shadow mapping
    if (equalsIgnoreCase(name, "PCSS")) {
        activateSoftShadow(SoftShadowTechnique::PCSS);
        return true;
    }
    if (equalsIgnoreCase(name, "SAVSM")) {
        activateSoftShadow(SoftShadowTechnique::SAVSM);
        return true;
    }
    if (equalsIgnoreCase(name, "VSSM")) {
        activateSoftShadow(SoftShadowTechnique::VSSM);
        return true;
    }
    if (equalsIgnoreCase(name, "ESSM")) {
        activateSoftShadow(SoftShadowTechnique::ESSM);
        return true;
    }
    if (equalsIgnoreCase(name, "MSSM")) {
        activateSoftShadow(SoftShadowTechnique::MSSM);
        return true;
    }
    if (equalsIgnoreCase(name, "RBSSM")) {
        activateSoftShadow(SoftShadowTechnique::RBSSM);
        return true;
    }
    if (equalsIgnoreCase(name, "EDTSSM")) {
#ifdef RTS_HAS_CUDA
        activateSoftShadow(SoftShadowTechnique::EDTSSM);
        return true;
#else
        fprintf(stderr, "ERROR: Technique \"%s\" requires CUDA Toolkit (build with nvcc enabled).\n", name);
        return false;
#endif
    }
    if (equalsIgnoreCase(name, "SSPCSS")) {
        activateSoftShadow(SoftShadowTechnique::SSPCSS);
        return true;
    }
    if (equalsIgnoreCase(name, "SSABSS")) {
        activateSoftShadow(SoftShadowTechnique::SSABSS);
        return true;
    }
    if (equalsIgnoreCase(name, "SSSM")) {
        activateSoftShadow(SoftShadowTechnique::SSSM);
        return true;
    }
    if (equalsIgnoreCase(name, "SSRBSSM")) {
        activateSoftShadow(SoftShadowTechnique::SSRBSSM);
        return true;
    }
    if (equalsIgnoreCase(name, "SSEDTSSM")) {
#ifdef RTS_HAS_CUDA
        activateSoftShadow(SoftShadowTechnique::SSEDTSSM);
        return true;
#else
        fprintf(stderr, "ERROR: Technique \"%s\" requires CUDA Toolkit (build with nvcc enabled).\n", name);
        return false;
#endif
    }
    if (equalsIgnoreCase(name, "MonteCarlo")) {
        activateSoftShadow(SoftShadowTechnique::MonteCarlo);
        return true;
    }
    if (equalsIgnoreCase(name, "AdaptiveSampling")) {
        activateSoftShadow(SoftShadowTechnique::AdaptiveSampling);
        return true;
    }
    if (equalsIgnoreCase(name, "RBAdaptiveSampling")) {
        activateSoftShadow(SoftShadowTechnique::RBAdaptiveSampling);
        return true;
    }

    fprintf(stderr, "ERROR: Unknown technique \"%s\".\n", name);
    printValidTechniques();
    return false;
}

void cleanupAll() {
    g_shadowVolumesRenderer.cleanup();
    g_hardShadowRenderer.cleanup();
    g_softShadowRenderer.cleanup();
    g_ctx.cleanup();
    destroyOffscreenTarget(g_offscreenTarget);
}

void reshape(int w, int h) {
    if (g_appOptions.offscreen) {
        return;
    }
    g_ctx.windowWidth = w;
    g_ctx.windowHeight = h;
}

void display() {
    beginFrameTiming(g_appOptions);

    switch (g_activeCategory) {
    case ShadowCategory::ShadowVolumes:
        g_shadowVolumesRenderer.render(g_ctx);
        break;
    case ShadowCategory::HardShadowMapping:
        g_hardShadowRenderer.render(g_ctx);
        break;
    case ShadowCategory::SoftShadowMapping:
        g_softShadowRenderer.render(g_ctx);
        break;
    }

    FrameCaptureResult captureResult =
        endFrameAndMaybeCapture(g_appOptions, g_ctx.windowWidth, g_ctx.windowHeight, g_ctx.outputFBO);
    if (g_appOptions.offscreen) {
        if (captureResult != FrameCaptureResult::Continue) {
            g_offscreenDone = true;
            g_offscreenExitCode = (captureResult == FrameCaptureResult::Captured) ? 0 : 1;
        }
        return;
    }
    glutSwapBuffers();
    glutPostRedisplay();
}

void idle() {
    calculateFPS(g_frameCount, g_currentTime, g_previousTime, g_fps);

    if (g_ctx.animationOn) {
        if (!g_ctx.stop) {
            g_ctx.animation += 6.0f;
        }
        if (g_ctx.animation == 1800.0f) {
            g_ctx.animation = -1800.0f;
        }
    }
}

void keyboard(unsigned char key, int /*x*/, int /*y*/) {
    switch (key) {
    case 27:
        cleanupAll();
        exit(0);
    case 's':
        g_softShadowRenderer.toggleSAT(g_ctx);
        break;
    case 'k':
        if (g_activeCategory == ShadowCategory::HardShadowMapping) {
            std::cout << g_hardShadowRenderer.getGaussianKernelOrder() << '\n';
        } else {
            std::cout << g_ctx.shadowParams.kernelSize << '\n';
        }
        break;
    case 'b':
        std::cout << g_ctx.blockerSearchSize << '\n';
        break;
    case 'q':
        std::cout << g_softShadowRenderer.getQuadTreeShadowMapSamples() << '\n';
        break;
    default:
        break;
    }
}

void specialKeyboard(int key, int /*x*/, int /*y*/) {
    float savedZ = 0.0f;
    switch (key) {
    case GLUT_KEY_UP:
        if (g_cameraOn) {
            if (g_translationOn) {
                g_ctx.cameraEye[1] += g_ctx.vel;
                g_ctx.cameraAt[1] += g_ctx.vel;
            }
            if (g_rotationOn) {
                savedZ = g_ctx.cameraAt[2];
                g_ctx.cameraAt = glm::mat3(glm::rotate(5.0f * g_ctx.vel, glm::vec3(1.0f, 0.0f, 0.0f))) * g_ctx.cameraAt;
                g_ctx.cameraAt[2] = savedZ;
                g_ctx.cameraUp =
                    glm::mat3(glm::rotate(5.0f * g_ctx.vel, glm::vec3(1.0f, 0.0f, 0.0f))) * glm::vec3(0.0f, 1.0f, 0.0f);
            }
        } else {
            if (g_translationOn) {
                g_ctx.translationVector[1] += g_ctx.vel;
            }
            if (g_rotationOn) {
                g_ctx.rotationAngles[1] += 5.0f * g_ctx.vel;
            }
        }
        if (g_lightTranslationOn) {
            g_ctx.lightTranslationVector[1] += 5.0f * g_ctx.vel;
        }
        if (g_shadowIntensityOn) {
            g_ctx.shadowIntensity += 0.05f;
        }
        if (g_changeKernelSizeOn) {
            if (g_activeCategory == ShadowCategory::HardShadowMapping) {
                g_hardShadowRenderer.adjustGaussianKernelOrder(2);
            } else {
                g_softShadowRenderer.adjustKernelSize(g_ctx, 2);
            }
        }
        if (g_changePenumbraSizeOn) {
            g_ctx.penumbraSize++;
        }
        if (g_changeBlockerSearchSizeOn) {
            g_ctx.blockerSearchSize += 2;
        }
        break;
    case GLUT_KEY_DOWN:
        if (g_cameraOn) {
            if (g_translationOn) {
                g_ctx.cameraEye[1] -= g_ctx.vel;
                g_ctx.cameraAt[1] -= g_ctx.vel;
            }
            if (g_rotationOn) {
                savedZ = g_ctx.cameraAt[2];
                g_ctx.cameraAt =
                    glm::mat3(glm::rotate(-5.0f * g_ctx.vel, glm::vec3(1.0f, 0.0f, 0.0f))) * g_ctx.cameraAt;
                g_ctx.cameraAt[2] = savedZ;
                g_ctx.cameraUp = glm::mat3(glm::rotate(-5.0f * g_ctx.vel, glm::vec3(1.0f, 0.0f, 0.0f))) *
                                 glm::vec3(0.0f, 1.0f, 0.0f);
            }
        } else {
            if (g_translationOn) {
                g_ctx.translationVector[1] -= g_ctx.vel;
            }
            if (g_rotationOn) {
                g_ctx.rotationAngles[1] -= 5.0f * g_ctx.vel;
            }
        }
        if (g_lightTranslationOn) {
            g_ctx.lightTranslationVector[1] -= 5.0f * g_ctx.vel;
        }
        if (g_shadowIntensityOn) {
            g_ctx.shadowIntensity -= 0.05f;
        }
        if (g_changeKernelSizeOn) {
            if (g_activeCategory == ShadowCategory::HardShadowMapping) {
                g_hardShadowRenderer.adjustGaussianKernelOrder(-2);
            } else {
                g_softShadowRenderer.adjustKernelSize(g_ctx, -2);
            }
        }
        if (g_changePenumbraSizeOn && g_ctx.penumbraSize > 1) {
            g_ctx.penumbraSize--;
        }
        if (g_changeBlockerSearchSizeOn && g_ctx.blockerSearchSize > 3) {
            g_ctx.blockerSearchSize -= 2;
        }
        break;
    case GLUT_KEY_LEFT:
        if (g_cameraOn) {
            if (g_translationOn) {
                g_ctx.cameraEye[0] -= g_ctx.vel;
                g_ctx.cameraAt[0] -= g_ctx.vel;
            }
            if (g_rotationOn) {
                savedZ = g_ctx.cameraAt[2];
                g_ctx.cameraAt =
                    glm::mat3(glm::rotate(-5.0f * g_ctx.vel, glm::vec3(0.0f, 1.0f, 0.0f))) * g_ctx.cameraAt;
                g_ctx.cameraAt[2] = savedZ;
                g_ctx.cameraUp = glm::mat3(glm::rotate(-5.0f * g_ctx.vel, glm::vec3(0.0f, 1.0f, 0.0f))) *
                                 glm::vec3(0.0f, 1.0f, 0.0f);
            }
        } else {
            if (g_translationOn) {
                g_ctx.translationVector[0] -= g_ctx.vel;
            }
            if (g_rotationOn) {
                g_ctx.rotationAngles[0] -= 5.0f * g_ctx.vel;
            }
        }
        if (g_lightTranslationOn) {
            g_ctx.lightTranslationVector[0] -= 5.0f * g_ctx.vel;
        }
        break;
    case GLUT_KEY_RIGHT:
        if (g_cameraOn) {
            if (g_translationOn) {
                g_ctx.cameraEye[0] += g_ctx.vel;
                g_ctx.cameraAt[0] += g_ctx.vel;
            }
            if (g_rotationOn) {
                savedZ = g_ctx.cameraAt[2];
                g_ctx.cameraAt = glm::mat3(glm::rotate(5.0f * g_ctx.vel, glm::vec3(0.0f, 1.0f, 0.0f))) * g_ctx.cameraAt;
                g_ctx.cameraAt[2] = savedZ;
                g_ctx.cameraUp =
                    glm::mat3(glm::rotate(5.0f * g_ctx.vel, glm::vec3(0.0f, 1.0f, 0.0f))) * glm::vec3(0.0f, 1.0f, 0.0f);
            }
        } else {
            if (g_translationOn) {
                g_ctx.translationVector[0] += g_ctx.vel;
            }
            if (g_rotationOn) {
                g_ctx.rotationAngles[0] += 5.0f * g_ctx.vel;
            }
        }
        if (g_lightTranslationOn) {
            g_ctx.lightTranslationVector[0] += 5.0f * g_ctx.vel;
        }
        break;
    case GLUT_KEY_PAGE_UP:
        if (g_cameraOn) {
            if (g_translationOn) {
                g_ctx.cameraEye[2] += g_ctx.vel;
                g_ctx.cameraAt[2] += g_ctx.vel;
            }
            if (g_rotationOn) {
                g_ctx.cameraAt = glm::mat3(glm::rotate(5.0f * g_ctx.vel, glm::vec3(0.0f, 0.0f, 1.0f))) * g_ctx.cameraAt;
                g_ctx.cameraUp =
                    glm::mat3(glm::rotate(5.0f * g_ctx.vel, glm::vec3(0.0f, 0.0f, 1.0f))) * glm::vec3(0.0f, 1.0f, 0.0f);
            }
        } else {
            if (g_translationOn) {
                g_ctx.translationVector[2] += g_ctx.vel;
            }
            if (g_rotationOn) {
                g_ctx.rotationAngles[2] += 5.0f * g_ctx.vel;
            }
        }
        if (g_lightTranslationOn) {
            g_ctx.lightTranslationVector[2] += 5.0f * g_ctx.vel;
        }
        break;
    case GLUT_KEY_PAGE_DOWN:
        if (g_cameraOn) {
            if (g_translationOn) {
                g_ctx.cameraEye[2] -= g_ctx.vel;
                g_ctx.cameraAt[2] -= g_ctx.vel;
            }
            if (g_rotationOn) {
                g_ctx.cameraAt =
                    glm::mat3(glm::rotate(-5.0f * g_ctx.vel, glm::vec3(0.0f, 0.0f, 1.0f))) * g_ctx.cameraAt;
                g_ctx.cameraUp = glm::mat3(glm::rotate(-5.0f * g_ctx.vel, glm::vec3(0.0f, 0.0f, 1.0f))) *
                                 glm::vec3(0.0f, 1.0f, 0.0f);
            }
        } else {
            if (g_translationOn) {
                g_ctx.translationVector[2] -= g_ctx.vel;
            }
            if (g_rotationOn) {
                g_ctx.rotationAngles[2] -= 5.0f * g_ctx.vel;
            }
        }
        if (g_lightTranslationOn) {
            g_ctx.lightTranslationVector[2] -= 5.0f * g_ctx.vel;
        }
        break;
    default:
        break;
    }
}

void shadowVolumesMenu(int id) {
    if (id == 0) {
        activateShadowVolumes();
    }
}

void hardShadowFilteringMenu(int id) {
    switch (id) {
    case 0:
        activateHardShadow(HardShadowTechnique::BilinearPCF);
        break;
    case 1:
        activateHardShadow(HardShadowTechnique::TricubicPCF);
        break;
    case 2:
        activateHardShadow(HardShadowTechnique::VSM);
        break;
    case 3:
        activateHardShadow(HardShadowTechnique::ESM);
        break;
    case 4:
        activateHardShadow(HardShadowTechnique::EVSM);
        break;
    case 5:
        activateHardShadow(HardShadowTechnique::MSM);
        break;
    default:
        break;
    }
}

void hardShadowRbsmMenu(int id) {
    switch (id) {
    case 0:
        activateHardShadow(HardShadowTechnique::ConservativeSMSR);
        break;
    case 1:
        activateHardShadow(HardShadowTechnique::NonConservativeSMSR);
        break;
    case 2:
        activateHardShadow(HardShadowTechnique::RSMSS);
        break;
    case 3:
        activateHardShadow(HardShadowTechnique::RPCFPlusSMSR);
        break;
    case 4:
        activateHardShadow(HardShadowTechnique::RPCFPlusRSMSS);
        break;
#ifdef RTS_HAS_CUDA
    case 5:
        activateHardShadow(HardShadowTechnique::EDTSM);
        break;
#endif
    default:
        break;
    }
}

void hardShadowMainMenu(int id) {
    if (id == 0) {
        activateHardShadow(HardShadowTechnique::TraditionalSM);
    }
}

void accurateSoftShadowMenu(int id) {
    switch (id) {
    case 0:
        activateSoftShadow(SoftShadowTechnique::MonteCarlo);
        break;
    case 1:
        activateSoftShadow(SoftShadowTechnique::AdaptiveSampling);
        break;
    case 2:
        activateSoftShadow(SoftShadowTechnique::RBAdaptiveSampling);
        break;
    case 3:
        g_softShadowRenderer.setAdaptiveSamplingLowerAccuracy(g_ctx);
        break;
    default:
        break;
    }
}

void plausibleSoftShadowMenu(int id) {
    switch (id) {
    case 0:
        activateSoftShadow(SoftShadowTechnique::PCSS);
        break;
    case 1:
        activateSoftShadow(SoftShadowTechnique::SAVSM);
        break;
    case 2:
        activateSoftShadow(SoftShadowTechnique::VSSM);
        break;
    case 3:
        activateSoftShadow(SoftShadowTechnique::ESSM);
        break;
    case 4:
        activateSoftShadow(SoftShadowTechnique::MSSM);
        break;
    case 5:
        activateSoftShadow(SoftShadowTechnique::RBSSM);
        break;
#ifdef RTS_HAS_CUDA
    case 6:
        activateSoftShadow(SoftShadowTechnique::EDTSSM);
        break;
#endif
    default:
        break;
    }
}

void screenSpaceSoftShadowMenu(int id) {
    switch (id) {
    case 0:
        activateSoftShadow(SoftShadowTechnique::SSPCSS);
        break;
    case 1:
        activateSoftShadow(SoftShadowTechnique::SSABSS);
        break;
    case 2:
        activateSoftShadow(SoftShadowTechnique::SSSM);
        break;
    case 3:
        activateSoftShadow(SoftShadowTechnique::SSRBSSM);
        break;
#ifdef RTS_HAS_CUDA
    case 4:
        activateSoftShadow(SoftShadowTechnique::SSEDTSSM);
        break;
#endif
    default:
        break;
    }
}

void shadowParametersMenu(int id) {
    switch (id) {
    case 0:
        g_shadowIntensityOn = !g_shadowIntensityOn;
        break;
    case 1:
        g_changeKernelSizeOn = !g_changeKernelSizeOn;
        break;
    case 2:
        g_changePenumbraSizeOn = !g_changePenumbraSizeOn;
        break;
    case 3:
        g_changeBlockerSearchSizeOn = !g_changeBlockerSearchSizeOn;
        break;
    default:
        break;
    }
}

void transformationMenu(int id) {
    switch (id) {
    case 0:
        g_translationOn = true;
        g_rotationOn = false;
        break;
    case 1:
        g_rotationOn = true;
        g_translationOn = false;
        break;
    case 2:
        g_lightTranslationOn = !g_lightTranslationOn;
        g_translationOn = false;
        break;
    case 3:
        g_cameraOn = !g_cameraOn;
        break;
    default:
        break;
    }
}

void otherFunctionsMenu(int id) {
    switch (id) {
    case 0:
        if (g_ctx.animationOn) {
            g_ctx.stop = true;
            std::cout << g_ctx.animation << '\n';
        } else {
            g_ctx.animationOn = true;
        }
        break;
    case 1: {
        glm::vec3 lightEye = (g_activeCategory == ShadowCategory::SoftShadowMapping)
                                 ? g_softShadowRenderer.getLightEye(g_ctx)
                                 : g_ctx.computeLightPosition();
        glm::vec3 lightAt = (g_activeCategory == ShadowCategory::SoftShadowMapping)
                                ? g_softShadowRenderer.getLightAt(g_ctx)
                                : g_ctx.lightAt;
        printf("LightPosition: %f %f %f\n", lightEye[0], lightEye[1], lightEye[2]);
        printf("LightAt: %f %f %f\n", lightAt[0], lightAt[1], lightAt[2]);
        printf("CameraPosition: %f %f %f\n", g_ctx.cameraEye[0], g_ctx.cameraEye[1], g_ctx.cameraEye[2]);
        printf("CameraAt: %f %f %f\n", g_ctx.cameraAt[0], g_ctx.cameraAt[1], g_ctx.cameraAt[2]);
        printf("Global Translation: %f %f %f\n", g_ctx.translationVector[0], g_ctx.translationVector[1],
               g_ctx.translationVector[2]);
        printf("Global Rotation: %f %f %f\n", g_ctx.rotationAngles[0], g_ctx.rotationAngles[1],
               g_ctx.rotationAngles[2]);
        break;
    }
    default:
        break;
    }
}

void mainMenu(int /*id*/) {}

void createMenu() {
    GLint shadowVolumesMenuID = glutCreateMenu(shadowVolumesMenu);
    glutAddMenuEntry("Stencil Shadow Volumes (Hard Shadow)", 0);

    GLint hardShadowFilteringMenuID = glutCreateMenu(hardShadowFilteringMenu);
    glutAddMenuEntry("Bilinear Percentage-Closer Filtering", 0);
    glutAddMenuEntry("Tricubic Percentage-Closer Filtering", 1);
    glutAddMenuEntry("Variance Shadow Mapping", 2);
    glutAddMenuEntry("Exponential Shadow Mapping", 3);
    glutAddMenuEntry("Exponential Variance Shadow Mapping", 4);
    glutAddMenuEntry("Moment Shadow Mapping", 5);

    GLint hardShadowRbsmMenuID = glutCreateMenu(hardShadowRbsmMenu);
    glutAddMenuEntry("Conservative Revectorization-based Shadow Mapping", 0);
    glutAddMenuEntry("Non-Conservative Revectorization-based Shadow Mapping", 1);
    glutAddMenuEntry("Revectorization-based Filtering (1D)", 2);
    glutAddMenuEntry("Revectorization-based Percentage-Closer Filtering (v. 1)", 3);
    glutAddMenuEntry("Revectorization-based Percentage-Closer Filtering (v. 2)", 4);
#ifdef RTS_HAS_CUDA
    glutAddMenuEntry("Euclidean Distance Transform Shadow Mapping (CUDA)", 5);
#endif

    GLint hardShadowMenuID = glutCreateMenu(hardShadowMainMenu);
    glutAddMenuEntry("Traditional Shadow Mapping", 0);
    glutAddSubMenu("Shadow Filtering", hardShadowFilteringMenuID);
    glutAddSubMenu("RBSM", hardShadowRbsmMenuID);

    GLint accurateSoftShadowMenuID = glutCreateMenu(accurateSoftShadowMenu);
    glutAddMenuEntry("Monte-Carlo Sampling", 0);
    glutAddMenuEntry("Adaptive Light Source Sampling", 1);
    glutAddMenuEntry("Revectorization-Based Adaptive Light Source Sampling", 2);
    glutAddMenuEntry("Adaptive Light Source Sampling (Lower Accuracy)", 3);

    GLint plausibleSoftShadowMenuID = glutCreateMenu(plausibleSoftShadowMenu);
    glutAddMenuEntry("Percentage-Closer Soft Shadow Mapping", 0);
    glutAddMenuEntry("Summed-Area Variance Shadow Mapping", 1);
    glutAddMenuEntry("Variance Soft Shadow Mapping", 2);
    glutAddMenuEntry("Exponential Soft Shadow Mapping", 3);
    glutAddMenuEntry("Moment Soft Shadow Mapping", 4);
    glutAddMenuEntry("Revectorization-based Soft Shadow Mapping", 5);
#ifdef RTS_HAS_CUDA
    glutAddMenuEntry("Euclidean Distance Transform Soft Shadow Mapping (CUDA)", 6);
#endif

    GLint screenSpaceSoftShadowMenuID = glutCreateMenu(screenSpaceSoftShadowMenu);
    glutAddMenuEntry("Screen-Space Percentage-Closer Soft Shadow Mapping", 0);
    glutAddMenuEntry("Screen-Space Anisotropic Blurred Soft Shadow Mapping", 1);
    glutAddMenuEntry("Separable Soft Shadow Mapping", 2);
    glutAddMenuEntry("Screen-Space Revectorization-based Soft Shadow Mapping", 3);
#ifdef RTS_HAS_CUDA
    glutAddMenuEntry("Screen-Space Euclidean Distance Transform Soft Shadow Mapping (CUDA)", 4);
#endif

    GLint softShadowMenuID = glutCreateMenu(mainMenu);
    glutAddSubMenu("Accurate Soft Shadow Mapping", accurateSoftShadowMenuID);
    glutAddSubMenu("Plausible Soft Shadow Mapping", plausibleSoftShadowMenuID);
    glutAddSubMenu("Screen-Space Soft Shadow Mapping", screenSpaceSoftShadowMenuID);

    GLint shadowParametersMenuID = glutCreateMenu(shadowParametersMenu);
    glutAddMenuEntry("Shadow Intensity [On/Off]", 0);
    glutAddMenuEntry("Change Kernel Size [On/Off]", 1);
    glutAddMenuEntry("Change Penumbra Size [On/Off]", 2);
    glutAddMenuEntry("Change Blocker Search Size [On/Off]", 3);

    GLint transformationMenuID = glutCreateMenu(transformationMenu);
    glutAddMenuEntry("Translation", 0);
    glutAddMenuEntry("Rotation", 1);
    glutAddMenuEntry("Light Translation [On/Off]", 2);
    glutAddMenuEntry("Camera Movement [On/Off]", 3);

    GLint otherFunctionsMenuID = glutCreateMenu(otherFunctionsMenu);
    glutAddMenuEntry("Animation [On/Off]", 0);
    glutAddMenuEntry("Print Data", 1);

    glutCreateMenu(mainMenu);
    glutAddSubMenu("Shadow Volumes", shadowVolumesMenuID);
    glutAddSubMenu("Hard Shadow Mapping", hardShadowMenuID);
    glutAddSubMenu("Soft Shadow Mapping", softShadowMenuID);
    glutAddSubMenu("Shadow Parameters", shadowParametersMenuID);
    glutAddSubMenu("Transformation", transformationMenuID);
    glutAddSubMenu("Other Functions", otherFunctionsMenuID);
    glutAttachMenu(GLUT_RIGHT_BUTTON);
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (!parseAppArguments(argc, argv, g_appOptions)) {
            return 1;
        }

        if (g_appOptions.width > 0) {
            g_ctx.windowWidth = g_appOptions.width;
        }
        if (g_appOptions.height > 0) {
            g_ctx.windowHeight = g_appOptions.height;
        }

        glutInit(&argc, argv);
        glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH | GLUT_ALPHA | GLUT_STENCIL);
        if (g_appOptions.offscreen) {
            glutInitWindowSize(1, 1);
        } else {
            glutInitWindowSize(g_ctx.windowWidth, g_ctx.windowHeight);
        }
        glutCreateWindow("Real-Time Shadows");
        if (g_appOptions.offscreen) {
            glutHideWindow();
        }

        glutReshapeFunc(reshape);
        glutDisplayFunc(display);
        glutIdleFunc(idle);
        glutKeyboardFunc(keyboard);
        glutSpecialFunc(specialKeyboard);

        glewInit();
        if (g_appOptions.offscreen) {
            if (!createOffscreenTarget(g_ctx.windowWidth, g_ctx.windowHeight, g_offscreenTarget)) {
                return 1;
            }
            g_ctx.outputFBO = g_offscreenTarget.fbo;
        }

        g_ctx.initCommonResources(g_appOptions.configFile);
        if (!selectTechniqueByName(g_appOptions.technique)) {
            cleanupAll();
            return 1;
        }

        if (!g_appOptions.offscreen) {
            createMenu();
        }

        if (g_appOptions.offscreen) {
            while (!g_offscreenDone) {
                display();
            }
        } else {
            glutMainLoop();
        }

        cleanupAll();
        return g_offscreenExitCode;
    } catch (const std::exception &e) {
        fprintf(stderr, "ERROR: Unhandled exception: %s\n", e.what());
        return 1;
    } catch (...) {
        fprintf(stderr, "ERROR: Unknown unhandled exception\n");
        return 1;
    }
}
