#ifndef PBA2D_COMPUTE_H
#define PBA2D_COMPUTE_H

#include <GL/glew.h>
#include "GLResources.h"

class Pba2DCompute {
  public:
    Pba2DCompute() = default;
    ~Pba2DCompute();

    Pba2DCompute(const Pba2DCompute &) = delete;
    Pba2DCompute &operator=(const Pba2DCompute &) = delete;
    Pba2DCompute(Pba2DCompute &&) = delete;
    Pba2DCompute &operator=(Pba2DCompute &&) = delete;

    void ensureInitialized(int width, int height);
    void computeHardShadowEDT(GLuint hardShadowTex, GLuint positionTex, float penumbraSize, float shadowIntensity,
                              float zNear, float zFar);
    void computeSoftShadowEDT(GLuint inputTex, GLuint positionTex, float shadowIntensity, float zNear, float zFar);

    [[nodiscard]] GLuint outputTexture() const noexcept { return edtOutputTex.id(); }
    void reset() noexcept;

  private:
    void runPba2D(int floodBand, int maurerBand, int colorBand);
    void runTranspose(GLuint srcSsbo, GLuint dstSsbo, int srcWidth, int srcHeight);

    bool initialized = false;
    int origWidth = 0;
    int origHeight = 0;
    int paddedWidth = 0;
    int paddedHeight = 0;

    GLuint buf0 = 0;
    GLuint buf1 = 0;
    GLuint bufTransposed = 0;
    Texture2D edtOutputTex;

    ShaderProgram initHardShadowShader;
    ShaderProgram initSoftShadowShader;
    ShaderProgram floodDownShader;
    ShaderProgram floodUpShader;
    ShaderProgram propagateInterbandShader;
    ShaderProgram updateVerticalShader;
    ShaderProgram transposeShader;
    ShaderProgram proximatePointsShader;
    ShaderProgram createForwardPointersShader;
    ShaderProgram mergeBandsShader;
    ShaderProgram doubleToSingleListShader;
    ShaderProgram colorShader;
    ShaderProgram normalizeHardShadowShader;
    ShaderProgram softShadowEdtShader;
};

#endif
