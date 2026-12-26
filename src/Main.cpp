#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <print>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <GL/glew.h>
#if __has_include(<GL/freeglut.h>)
#include <GL/freeglut.h>
#else
#include <GL/glut.h>
#endif
#include <glm/gtc/matrix_transform.hpp>
#include "AppContext.h"
#include "AppUtils.h"
#include "HardShadowRenderer.h"
#include "RayTracingRenderer.h"
#include "ShadowVolumesRenderer.h"
#include "SoftShadowRenderer.h"

#ifdef _WIN32
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}
#endif

namespace {

enum class MenuGroup : std::uint8_t {
    RayTracing,
    ShadowVolumes,
    HardMain,
    FilteredHardMain,
    FilteredHardRbsm,
    SoftAccurate,
    SoftPlausible,
    SoftScreenSpace,
};

struct TechniqueDesc {
    TechniqueId id;
    ShadowCategory category;
    MenuGroup menuGroup;
    std::string_view cliName;
    std::string_view cliAlias;
    const char *menuLabel;
};

constexpr auto kTechniques = std::to_array<TechniqueDesc>({
    {TechniqueId::RayTracing, ShadowCategory::RayTracing, MenuGroup::RayTracing, "RayTracing", "OptiX",
     "OptiX Ray-Traced Hard Shadows (Pure RT)"},
    {TechniqueId::HybridRayTracing, ShadowCategory::RayTracing, MenuGroup::RayTracing, "HybridRayTracing", "HybridRT",
     "Hybrid Raster + OptiX Ray-Traced Shadows"},
    {TechniqueId::LeakTracing, ShadowCategory::RayTracing, MenuGroup::RayTracing, "LeakTracing", "LtEVSM",
     "Leak Tracing (LtEVSM + OptiX)"},

    {TechniqueId::ShadowVolumes, ShadowCategory::ShadowVolumes, MenuGroup::ShadowVolumes, "HardShadow", "ShadowVolumes",
     "Stencil Shadow Volumes (Hard Shadow)"},
    {TechniqueId::CCShadowVolumes, ShadowCategory::ShadowVolumes, MenuGroup::ShadowVolumes, "CCShadowVolumes", "CCSV",
     "CC Shadow Volumes (Culling & Clamping)"},
    {TechniqueId::PerTriangleHSV, ShadowCategory::ShadowVolumes, MenuGroup::ShadowVolumes, "PerTriangleHSV", "PTHSV",
     "Per-Triangle Hierarchical Shadow Volumes"},
    {TechniqueId::ZPPlus, ShadowCategory::ShadowVolumes, MenuGroup::ShadowVolumes, "ZPPlus", "ZPass",
     "ZP+ Stencil Shadow Volumes (Correct Z-Pass)"},

    {TechniqueId::TraditionalSM, ShadowCategory::HardShadowMapping, MenuGroup::HardMain, "TraditionalSM", "",
     "Traditional Shadow Mapping"},
    {TechniqueId::ConservativeSMSR, ShadowCategory::HardShadowMapping, MenuGroup::HardMain, "ConservativeSMSR", "",
     "Conservative Revectorization-based Shadow Mapping"},
    {TechniqueId::NonConservativeSMSR, ShadowCategory::HardShadowMapping, MenuGroup::HardMain, "NonConservativeSMSR",
     "", "Non-Conservative Revectorization-based Shadow Mapping"},
    {TechniqueId::ShadowSilhouetteMaps, ShadowCategory::HardShadowMapping, MenuGroup::HardMain, "ShadowSilhouetteMaps",
     "SSM", "Shadow Silhouette Maps"},
    {TechniqueId::AliasFreeShadowMaps, ShadowCategory::HardShadowMapping, MenuGroup::HardMain, "AliasFreeShadowMaps",
     "AFSM", "Alias-Free Shadow Maps (Irregular Z-Buffer)"},
    {TechniqueId::RGSM, ShadowCategory::HardShadowMapping, MenuGroup::HardMain, "RGSM", "ReconstructableGSM",
     "Reconstructable Geometry Shadow Maps"},
    {TechniqueId::SPSM, ShadowCategory::HardShadowMapping, MenuGroup::HardMain, "SPSM", "SubPixelSM",
     "Sub-Pixel Shadow Mapping"},

    {TechniqueId::BilinearPCF, ShadowCategory::FilteredHardShadow, MenuGroup::FilteredHardMain, "BilinearPCF", "",
     "Bilinear Percentage-Closer Filtering"},
    {TechniqueId::TricubicPCF, ShadowCategory::FilteredHardShadow, MenuGroup::FilteredHardMain, "TricubicPCF", "",
     "Tricubic Percentage-Closer Filtering"},
    {TechniqueId::VSM, ShadowCategory::FilteredHardShadow, MenuGroup::FilteredHardMain, "VSM", "",
     "Variance Shadow Mapping"},
    {TechniqueId::ESM, ShadowCategory::FilteredHardShadow, MenuGroup::FilteredHardMain, "ESM", "",
     "Exponential Shadow Mapping"},
    {TechniqueId::EVSM, ShadowCategory::FilteredHardShadow, MenuGroup::FilteredHardMain, "EVSM", "",
     "Exponential Variance Shadow Mapping"},
    {TechniqueId::MSM, ShadowCategory::FilteredHardShadow, MenuGroup::FilteredHardMain, "MSM", "",
     "Moment Shadow Mapping"},
    {TechniqueId::RSMSS, ShadowCategory::FilteredHardShadow, MenuGroup::FilteredHardRbsm, "RSMSS", "",
     "Revectorization-based Filtering (1D)"},
    {TechniqueId::RPCFPlusSMSR, ShadowCategory::FilteredHardShadow, MenuGroup::FilteredHardRbsm, "RPCFPlusSMSR", "",
     "Revectorization-based Percentage-Closer Filtering (v. 1)"},
    {TechniqueId::RPCFPlusRSMSS, ShadowCategory::FilteredHardShadow, MenuGroup::FilteredHardRbsm, "RPCFPlusRSMSS", "",
     "Revectorization-based Percentage-Closer Filtering (v. 2)"},
    {TechniqueId::EDTSM, ShadowCategory::FilteredHardShadow, MenuGroup::FilteredHardRbsm, "EDTSM", "",
     "Euclidean Distance Transform Shadow Mapping (Compute Shader)"},

    {TechniqueId::MonteCarlo, ShadowCategory::SoftShadowMapping, MenuGroup::SoftAccurate, "MonteCarlo", "",
     "Monte-Carlo Sampling"},
    {TechniqueId::AdaptiveSampling, ShadowCategory::SoftShadowMapping, MenuGroup::SoftAccurate, "AdaptiveSampling", "",
     "Adaptive Light Source Sampling"},
    {TechniqueId::RBAdaptiveSampling, ShadowCategory::SoftShadowMapping, MenuGroup::SoftAccurate, "RBAdaptiveSampling",
     "", "Revectorization-Based Adaptive Light Source Sampling"},
    {TechniqueId::PCSS, ShadowCategory::SoftShadowMapping, MenuGroup::SoftPlausible, "PCSS", "",
     "Percentage-Closer Soft Shadow Mapping"},
    {TechniqueId::SAVSM, ShadowCategory::SoftShadowMapping, MenuGroup::SoftPlausible, "SAVSM", "",
     "Summed-Area Variance Shadow Mapping"},
    {TechniqueId::VSSM, ShadowCategory::SoftShadowMapping, MenuGroup::SoftPlausible, "VSSM", "",
     "Variance Soft Shadow Mapping"},
    {TechniqueId::ESSM, ShadowCategory::SoftShadowMapping, MenuGroup::SoftPlausible, "ESSM", "",
     "Exponential Soft Shadow Mapping"},
    {TechniqueId::MSSM, ShadowCategory::SoftShadowMapping, MenuGroup::SoftPlausible, "MSSM", "",
     "Moment Soft Shadow Mapping"},
    {TechniqueId::RBSSM, ShadowCategory::SoftShadowMapping, MenuGroup::SoftPlausible, "RBSSM", "",
     "Revectorization-based Soft Shadow Mapping"},
    {TechniqueId::EDTSSM, ShadowCategory::SoftShadowMapping, MenuGroup::SoftPlausible, "EDTSSM", "",
     "Euclidean Distance Transform Soft Shadow Mapping (Compute Shader)"},
    {TechniqueId::SSPCSS, ShadowCategory::SoftShadowMapping, MenuGroup::SoftScreenSpace, "SSPCSS", "",
     "Screen-Space Percentage-Closer Soft Shadow Mapping"},
    {TechniqueId::SSABSS, ShadowCategory::SoftShadowMapping, MenuGroup::SoftScreenSpace, "SSABSS", "",
     "Screen-Space Anisotropic Blurred Soft Shadow Mapping"},
    {TechniqueId::SSSM, ShadowCategory::SoftShadowMapping, MenuGroup::SoftScreenSpace, "SSSM", "",
     "Separable Soft Shadow Mapping"},
    {TechniqueId::SSRBSSM, ShadowCategory::SoftShadowMapping, MenuGroup::SoftScreenSpace, "SSRBSSM", "",
     "Screen-Space Revectorization-based Soft Shadow Mapping"},
    {TechniqueId::SSEDTSSM, ShadowCategory::SoftShadowMapping, MenuGroup::SoftScreenSpace, "SSEDTSSM", "",
     "Screen-Space Euclidean Distance Transform Soft Shadow Mapping (Compute Shader)"},
});

constexpr int kMenuLowerAccuracySentinel = -1;

AppOptions g_appOptions;
OffscreenTarget g_offscreenTarget;
bool g_offscreenDone = false;
int g_offscreenExitCode = 0;

AppContext g_ctx;
RayTracingRenderer g_rayTracingRenderer;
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
    std::println(stderr, "Valid techniques:");
    for (const auto &entry : kTechniques) {
        if (!entry.cliAlias.empty()) {
            std::println(stderr, "  {} (alias: {})", entry.cliName, entry.cliAlias);
        } else {
            std::println(stderr, "  {}", entry.cliName);
        }
    }
}

void activateTechnique(const TechniqueDesc &desc) {
    switch (desc.category) {
    case ShadowCategory::RayTracing:
        g_rayTracingRenderer.selectTechnique(g_ctx, desc.id);
        break;
    case ShadowCategory::ShadowVolumes:
        g_shadowVolumesRenderer.selectTechnique(g_ctx, desc.id);
        break;
    case ShadowCategory::HardShadowMapping:
    case ShadowCategory::FilteredHardShadow:
        g_hardShadowRenderer.selectTechnique(g_ctx, desc.id);
        break;
    case ShadowCategory::SoftShadowMapping:
        g_softShadowRenderer.selectTechnique(g_ctx, desc.id);
        break;
    }
    g_activeCategory = desc.category;
}

bool selectTechniqueByName(std::string_view name) {
    if (name.empty()) {
        g_hardShadowRenderer.selectTechnique(g_ctx, TechniqueId::TraditionalSM);
        g_activeCategory = ShadowCategory::HardShadowMapping;
        return true;
    }

    const auto it = std::ranges::find_if(kTechniques, [&](const TechniqueDesc &entry) {
        return equalsIgnoreCase(name, entry.cliName) ||
               (!entry.cliAlias.empty() && equalsIgnoreCase(name, entry.cliAlias));
    });
    if (it == kTechniques.end()) {
        std::println(stderr, "ERROR: Unknown technique \"{}\".", name);
        printValidTechniques();
        return false;
    }

    activateTechnique(*it);
    return true;
}

void cleanupAll() {
    cleanupFrameTiming();
    g_rayTracingRenderer.cleanup();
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
    case ShadowCategory::RayTracing:
        g_rayTracingRenderer.render(g_ctx);
        break;
    case ShadowCategory::ShadowVolumes:
        g_shadowVolumesRenderer.render(g_ctx);
        break;
    case ShadowCategory::HardShadowMapping:
    case ShadowCategory::FilteredHardShadow:
        g_hardShadowRenderer.render(g_ctx);
        break;
    case ShadowCategory::SoftShadowMapping:
        g_softShadowRenderer.render(g_ctx);
        break;
    }

    finishFrameClock(g_appOptions);
    if (g_activeCategory == ShadowCategory::RayTracing) {
        recordFramePreprocessMs(g_rayTracingRenderer.readLastPreprocessMs());
    }

    if (const FrameCaptureResult captureResult =
            endFrameAndMaybeCapture(g_appOptions, g_ctx.windowWidth, g_ctx.windowHeight, g_ctx.outputFBO);
        g_appOptions.offscreen) {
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

void keyboard(unsigned char key, [[maybe_unused]] int x, [[maybe_unused]] int y) {
    switch (key) {
    case 27:
        cleanupAll();
        std::exit(0);
    case 's':
        g_softShadowRenderer.toggleSAT(g_ctx);
        break;
    case 'k':
        if (g_activeCategory == ShadowCategory::HardShadowMapping ||
            g_activeCategory == ShadowCategory::FilteredHardShadow) {
            std::println("{}", g_hardShadowRenderer.getGaussianKernelOrder());
        } else {
            std::println("{}", g_ctx.shadowParams.kernelSize);
        }
        break;
    case 'b':
        std::println("{}", g_ctx.blockerSearchSize);
        break;
    case 'q':
        std::println("{}", g_softShadowRenderer.getQuadTreeShadowMapSamples());
        break;
    default:
        break;
    }
}

void specialKeyboard(int key, [[maybe_unused]] int x, [[maybe_unused]] int y) {
    int axis = -1;
    float sign = 0.0f;
    switch (key) {
    case GLUT_KEY_LEFT:
        axis = 0;
        sign = -1.0f;
        break;
    case GLUT_KEY_RIGHT:
        axis = 0;
        sign = 1.0f;
        break;
    case GLUT_KEY_DOWN:
        axis = 1;
        sign = -1.0f;
        break;
    case GLUT_KEY_UP:
        axis = 1;
        sign = 1.0f;
        break;
    case GLUT_KEY_PAGE_DOWN:
        axis = 2;
        sign = -1.0f;
        break;
    case GLUT_KEY_PAGE_UP:
        axis = 2;
        sign = 1.0f;
        break;
    default:
        return;
    }

    const float vel = static_cast<float>(g_ctx.vel);
    const float delta = sign * vel;
    if (g_cameraOn) {
        if (g_translationOn) {
            g_ctx.cameraEye[axis] += delta;
            g_ctx.cameraAt[axis] += delta;
        }
        if (g_rotationOn) {
            const float savedZ = g_ctx.cameraAt[2];
            glm::vec3 rotAxis(0.0f);
            // Match legacy camera rotation axes: UP/DOWN rotates around X, LEFT/RIGHT around Y, PGUP/PGDN around Z.
            const int rotAxisIndex = (axis == 0) ? 1 : (axis == 1) ? 0 : 2;
            rotAxis[rotAxisIndex] = 1.0f;
            const glm::mat3 rot(glm::rotate(glm::mat4(1.0f), glm::radians(sign * 5.0f * vel), rotAxis));
            g_ctx.cameraAt = rot * g_ctx.cameraAt;
            if (axis != 2) {
                g_ctx.cameraAt[2] = savedZ;
            }
            g_ctx.cameraUp = rot * glm::vec3(0.0f, 1.0f, 0.0f);
        }
    } else {
        if (g_translationOn) {
            g_ctx.translationVector[axis] += delta;
        }
        if (g_rotationOn) {
            g_ctx.rotationAngles[axis] += 5.0f * delta;
        }
    }

    if (g_lightTranslationOn) {
        g_ctx.lightTranslationVector[axis] += 5.0f * delta;
    }

    if (axis != 1) {
        return;
    }
    const int intSign = (sign > 0.0f) ? 1 : -1;
    if (g_shadowIntensityOn) {
        g_ctx.shadowIntensity += sign * 0.05f;
    }
    if (g_changeKernelSizeOn) {
        if (g_activeCategory == ShadowCategory::HardShadowMapping ||
            g_activeCategory == ShadowCategory::FilteredHardShadow) {
            g_hardShadowRenderer.adjustGaussianKernelOrder(2 * intSign);
        } else {
            g_softShadowRenderer.adjustKernelSize(g_ctx, 2 * intSign);
        }
    }
    if (g_changePenumbraSizeOn && (intSign > 0 || g_ctx.penumbraSize > 1)) {
        g_ctx.penumbraSize += intSign;
    }
    if (g_changeBlockerSearchSizeOn && (intSign > 0 || g_ctx.blockerSearchSize > 3)) {
        g_ctx.blockerSearchSize += 2 * intSign;
    }
}

void onTechniqueSelected(int tableIndex) {
    if (tableIndex == kMenuLowerAccuracySentinel) {
        g_softShadowRenderer.setAdaptiveSamplingLowerAccuracy(g_ctx);
        return;
    }
    if (tableIndex >= 0 && std::cmp_less(tableIndex, kTechniques.size())) {
        activateTechnique(kTechniques[static_cast<size_t>(tableIndex)]);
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
            std::println("{}", g_ctx.animation);
        } else {
            g_ctx.animationOn = true;
        }
        break;
    case 1: {
        const glm::vec3 lightEye = (g_activeCategory == ShadowCategory::SoftShadowMapping)
                                       ? g_softShadowRenderer.getLightEye(g_ctx)
                                       : g_ctx.computeLightPosition();
        const glm::vec3 lightAt = (g_activeCategory == ShadowCategory::SoftShadowMapping)
                                      ? g_softShadowRenderer.getLightAt(g_ctx)
                                      : g_ctx.lightAt;
        std::println("LightPosition: {} {} {}\n"
                     "LightAt: {} {} {}\n"
                     "CameraPosition: {} {} {}\n"
                     "CameraAt: {} {} {}\n"
                     "Global Translation: {} {} {}\n"
                     "Global Rotation: {} {} {}",
                     lightEye[0], lightEye[1], lightEye[2], lightAt[0], lightAt[1], lightAt[2], g_ctx.cameraEye[0],
                     g_ctx.cameraEye[1], g_ctx.cameraEye[2], g_ctx.cameraAt[0], g_ctx.cameraAt[1], g_ctx.cameraAt[2],
                     g_ctx.translationVector[0], g_ctx.translationVector[1], g_ctx.translationVector[2],
                     g_ctx.rotationAngles[0], g_ctx.rotationAngles[1], g_ctx.rotationAngles[2]);
        break;
    }
    default:
        break;
    }
}

void mainMenu([[maybe_unused]] int id) {}

GLint buildTechniqueSubmenu(MenuGroup group) {
    const GLint menuId = glutCreateMenu(onTechniqueSelected);
    for (const auto &[idx, entry] : std::views::enumerate(kTechniques)) {
        if (entry.menuGroup != group) {
            continue;
        }
        glutAddMenuEntry(entry.menuLabel, static_cast<int>(idx));
    }
    if (group == MenuGroup::SoftAccurate) {
        glutAddMenuEntry("Adaptive Light Source Sampling (Lower Accuracy)", kMenuLowerAccuracySentinel);
    }
    return menuId;
}

void createMenu() {
    const GLint rayTracingMenuID = buildTechniqueSubmenu(MenuGroup::RayTracing);
    const GLint shadowVolumesMenuID = buildTechniqueSubmenu(MenuGroup::ShadowVolumes);
    const GLint hardShadowMenuID = buildTechniqueSubmenu(MenuGroup::HardMain);
    const GLint filteredHardRbsmMenuID = buildTechniqueSubmenu(MenuGroup::FilteredHardRbsm);
    const GLint filteredHardShadowMenuID = buildTechniqueSubmenu(MenuGroup::FilteredHardMain);
    glutAddSubMenu("RBSM Filtering", filteredHardRbsmMenuID);

    const GLint accurateSoftShadowMenuID = buildTechniqueSubmenu(MenuGroup::SoftAccurate);
    const GLint plausibleSoftShadowMenuID = buildTechniqueSubmenu(MenuGroup::SoftPlausible);
    const GLint screenSpaceSoftShadowMenuID = buildTechniqueSubmenu(MenuGroup::SoftScreenSpace);

    const GLint softShadowMenuID = glutCreateMenu(mainMenu);
    glutAddSubMenu("Accurate Soft Shadow Mapping", accurateSoftShadowMenuID);
    glutAddSubMenu("Plausible Soft Shadow Mapping", plausibleSoftShadowMenuID);
    glutAddSubMenu("Screen-Space Soft Shadow Mapping", screenSpaceSoftShadowMenuID);

    const GLint shadowParametersMenuID = glutCreateMenu(shadowParametersMenu);
    glutAddMenuEntry("Shadow Intensity [On/Off]", 0);
    glutAddMenuEntry("Change Kernel Size [On/Off]", 1);
    glutAddMenuEntry("Change Penumbra Size [On/Off]", 2);
    glutAddMenuEntry("Change Blocker Search Size [On/Off]", 3);

    const GLint transformationMenuID = glutCreateMenu(transformationMenu);
    glutAddMenuEntry("Translation", 0);
    glutAddMenuEntry("Rotation", 1);
    glutAddMenuEntry("Light Translation [On/Off]", 2);
    glutAddMenuEntry("Camera Movement [On/Off]", 3);

    const GLint otherFunctionsMenuID = glutCreateMenu(otherFunctionsMenu);
    glutAddMenuEntry("Animation [On/Off]", 0);
    glutAddMenuEntry("Print Data", 1);

    glutCreateMenu(mainMenu);
    glutAddSubMenu("Ray Tracing", rayTracingMenuID);
    glutAddSubMenu("Shadow Volumes", shadowVolumesMenuID);
    glutAddSubMenu("Hard Shadow Mapping", hardShadowMenuID);
    glutAddSubMenu("Filtered Hard Shadows", filteredHardShadowMenuID);
    glutAddSubMenu("Soft Shadow Mapping", softShadowMenuID);
    glutAddSubMenu("Shadow Parameters", shadowParametersMenuID);
    glutAddSubMenu("Transformation", transformationMenuID);
    glutAddSubMenu("Other Functions", otherFunctionsMenuID);
    glutAttachMenu(GLUT_RIGHT_BUTTON);
}

void APIENTRY glDebugCallback([[maybe_unused]] GLenum source, GLenum type, GLuint id, GLenum severity,
                              [[maybe_unused]] GLsizei length, const GLchar *message,
                              [[maybe_unused]] const void *userParam) {
    if (severity == GL_DEBUG_SEVERITY_HIGH || severity == GL_DEBUG_SEVERITY_MEDIUM) {
        std::println(stderr, "[GL DEBUG type=0x{:x} id={} severity=0x{:x}] {}", type, id, severity, message);
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        auto parsedOptions = parseAppArguments(std::span(argv, static_cast<size_t>(std::max(argc, 0))));
        if (!parsedOptions) {
            std::println(stderr, "{}", parsedOptions.error());
            return 1;
        }
        g_appOptions = std::move(*parsedOptions);

        if (g_appOptions.width > 0) {
            g_ctx.windowWidth = g_appOptions.width;
        }
        if (g_appOptions.height > 0) {
            g_ctx.windowHeight = g_appOptions.height;
        }

        glutInit(&argc, argv);
#ifdef FREEGLUT
        glutInitContextVersion(4, 5);
        glutInitContextProfile(GLUT_CORE_PROFILE);
#endif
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

        glewExperimental = GL_TRUE;
        if (const GLenum glewStatus = glewInit(); glewStatus != GLEW_OK) {
            std::println(stderr, "ERROR: glewInit failed: {}",
                         reinterpret_cast<const char *>(glewGetErrorString(glewStatus)));
            return 1;
        }
        // Drain any spurious GL_INVALID_ENUM generated by GLEW on Core Profile initialization.
        while (glGetError() != GL_NO_ERROR) {
        }

        if (glDebugMessageCallback != nullptr) {
            glEnable(GL_DEBUG_OUTPUT);
            glDebugMessageCallback(glDebugCallback, nullptr);
            glDebugMessageControl(GL_DONT_CARE, GL_DONT_CARE, GL_DEBUG_SEVERITY_NOTIFICATION, 0, nullptr, GL_FALSE);
        }
        if (g_appOptions.offscreen) {
            auto offscreen = createOffscreenTarget(g_ctx.windowWidth, g_ctx.windowHeight);
            if (!offscreen) {
                std::println(stderr, "{}", offscreen.error());
                return 1;
            }
            g_offscreenTarget = *offscreen;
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
        std::fprintf(stderr, "ERROR: Unhandled exception: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "ERROR: Unknown unhandled exception\n");
        return 1;
    }
}
