/*
Author: Cao Thanh Tung
Date: 21/01/2010

File Name: pba2DHost.cu

===============================================================================

Copyright (c) 2010, School of Computing, National University of Singapore.
All rights reserved.

Project homepage: http://www.comp.nus.edu.sg/~tants/pba.html

If you use PBA and you like it or have comments on its usefulness etc., we
would love to hear from you at <tants@comp.nus.edu.sg>. You may share with us
your experience and any possibilities that we may improve the work/code.

===============================================================================

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

Redistributions of source code must retain the above copyright notice, this list of
conditions and the following disclaimer. Redistributions in binary form must reproduce
the above copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the distribution.

Neither the name of the National University of University nor the names of its contributors
may be used to endorse or promote products derived from this software without specific
prior written permission from the National University of Singapore.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO THE IMPLIED WARRANTIES
OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
TO, PROCUREMENT OF SUBSTITUTE  GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.

*/

#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <concepts>
#include <cstring>
#include <type_traits>
#include <utility>

#include "EDT/pba2D.h"

// Parameters for CUDA kernel executions
[[maybe_unused]] constexpr int BLOCKX = 16;
[[maybe_unused]] constexpr int BLOCKY = 16;
constexpr int BLOCKSIZE = 64;
constexpr int TILE_DIM = 16;
constexpr int BLOCK_ROWS = 8;

/****** Global Variables *******/
std::array<short2 *, 2> pbaTextures{nullptr, nullptr}; // Two textures used to compute 2D Voronoi Diagram
short2 *pbaTransposed = nullptr;

int pbaMemSize = 0;    // Size (in bytes) of a padded texture
int pbaOrigWidth = 0;  // Original unpadded texture width
int pbaOrigHeight = 0; // Original unpadded texture height
int pbaTexWidth = 0;   // Padded texture width (multiple of BLOCKSIZE)
int pbaTexHeight = 0;  // Padded texture height (multiple of BLOCKSIZE)

cudaTextureObject_t pbaTexObj0 = 0;
cudaTextureObject_t pbaTexObj1 = 0;
cudaTextureObject_t pbaTexObjTransposed = 0;
cudaTextureObject_t pbaTexImage = 0;
cudaTextureObject_t pbaTexGlobalPosition = 0;
std::array<cudaArray *, 2> arrayDevice{nullptr, nullptr};
static float *GPUNormalizedEDTImage = nullptr;

template <typename T>
concept DevicePointer = std::is_pointer_v<T>;

template <std::same_as<cudaTextureObject_t>... TexObjs> void destroyTextureObjects(TexObjs &...texObjs) {
    (
        [&](cudaTextureObject_t &texObj) {
            if (texObj) {
                cudaDestroyTextureObject(std::exchange(texObj, 0));
            }
        }(texObjs),
        ...);
}

template <DevicePointer... Ptrs> void freeDevicePointers(Ptrs &...ptrs) {
    (
        [&](auto *&ptr) {
            if (ptr != nullptr) {
                cudaFree(std::exchange(ptr, nullptr));
            }
        }(ptrs),
        ...);
}

static cudaTextureObject_t createLinearTextureObject(short2 *devPtr, size_t sizeInBytes) {
    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeLinear;
    resDesc.res.linear.devPtr = devPtr;
    resDesc.res.linear.desc = cudaCreateChannelDesc<short2>();
    resDesc.res.linear.sizeInBytes = sizeInBytes;

    cudaTextureDesc texDesc = {};
    texDesc.readMode = cudaReadModeElementType;

    cudaTextureObject_t texObj = 0;
    cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);
    return texObj;
}

static cudaTextureObject_t createArrayTextureObject(cudaArray_t array) {
    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = array;

    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 0;

    cudaTextureObject_t texObj = 0;
    cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);
    return texObj;
}

/********* Kernels ********/
#include "EDT/pba2DKernel.h"

///////////////////////////////////////////////////////////////////////////
//
// Initialize necessary memory for 2D Voronoi Diagram computation
// - textureSize: The size of the Discrete Voronoi Diagram (width = height)
//
///////////////////////////////////////////////////////////////////////////
void pba2DInitialization(int textureWidth, int textureHeight) {
    pbaOrigWidth = textureWidth;
    pbaOrigHeight = textureHeight;
    pbaTexWidth = ((textureWidth + BLOCKSIZE - 1) / BLOCKSIZE) * BLOCKSIZE;
    pbaTexHeight = ((textureHeight + BLOCKSIZE - 1) / BLOCKSIZE) * BLOCKSIZE;
    pbaMemSize = pbaTexWidth * pbaTexHeight * static_cast<int>(sizeof(short2));

    // Allocate 2 textures
    cudaMalloc(reinterpret_cast<void **>(&pbaTextures[0]), pbaMemSize);
    cudaMalloc(reinterpret_cast<void **>(&pbaTextures[1]), pbaMemSize);
    cudaMalloc(reinterpret_cast<void **>(&pbaTransposed), pbaMemSize);
    cudaMalloc(reinterpret_cast<void **>(&GPUNormalizedEDTImage),
               static_cast<size_t>(pbaOrigWidth) * static_cast<size_t>(pbaOrigHeight) * 4 * sizeof(float));

    pbaTexObj0 = createLinearTextureObject(pbaTextures[0], pbaMemSize);
    pbaTexObj1 = createLinearTextureObject(pbaTextures[1], pbaMemSize);
    pbaTexObjTransposed = createLinearTextureObject(pbaTransposed, pbaMemSize);
}

///////////////////////////////////////////////////////////////////////////
//
// Deallocate all allocated memory
//
///////////////////////////////////////////////////////////////////////////
void pba2DDeinitialization() {
    destroyTextureObjects(pbaTexObj0, pbaTexObj1, pbaTexObjTransposed);
    freeDevicePointers(pbaTextures[0], pbaTextures[1], pbaTransposed, GPUNormalizedEDTImage);
}

// Copy input to GPU
void pba2DInitializeInput(short *input) {
    cudaMemcpy(pbaTextures[0], input, pbaMemSize, cudaMemcpyHostToDevice);
}

void pba2DInitializeHardShadowInput() {
    initializeHardShadowInput<<<(pbaTexWidth * pbaTexHeight + 511) / 512, 512>>>(
        pbaTextures[0], pbaOrigHeight, pbaOrigWidth, pbaTexHeight, pbaTexWidth, pbaTexImage);
}

void pba2DInitializeSoftShadowInput(float siteValue) {
    initializeSoftShadowInput<<<(pbaTexWidth * pbaTexHeight + 511) / 512, 512>>>(
        pbaTextures[0], pbaOrigHeight, pbaOrigWidth, pbaTexHeight, pbaTexWidth, siteValue, pbaTexImage);
}

// In-place transpose a squared texture.
// Block orders are modified to optimize memory access.
// Point coordinates are also swapped.
void pba2DTranspose(short2 *output, short2 *input, int pbaTempWidth, int pbaTempHeight) {
    dim3 block(TILE_DIM, BLOCK_ROWS);
    dim3 grid(pbaTempWidth / TILE_DIM, pbaTempHeight / TILE_DIM);
    kernelTranspose<<<grid, block>>>(output, input, pbaTempWidth, pbaTempHeight);
}

// Phase 1 of PBA. m1 must divides texture size
void pba2DPhase1(int m1) {
    dim3 block = dim3(BLOCKSIZE);
    dim3 grid = dim3(pbaTexWidth / block.x, m1);

    // Flood vertically in their own bands
    kernelFloodDown<<<grid, block>>>(pbaTextures[1], pbaTexWidth, pbaTexHeight / m1, pbaTexObj0);

    kernelFloodUp<<<grid, block>>>(pbaTextures[1], pbaTexWidth, pbaTexHeight / m1, pbaTexObj1);

    // Passing information between bands
    grid = dim3(pbaTexWidth / block.x, m1);
    kernelPropagateInterband<<<grid, block>>>(pbaTextures[0], pbaTexWidth, pbaTexHeight, pbaTexHeight / m1, pbaTexObj1);

    kernelUpdateVertical<<<grid, block>>>(pbaTextures[1], pbaTexWidth, m1, pbaTexHeight / m1, pbaTexObj1, pbaTexObj0);
}

// Phase 2 of PBA. m2 must divides texture size
void pba2DPhase2(int m2) {
    // Compute proximate points locally in each band
    dim3 block = dim3(BLOCKSIZE);
    dim3 grid = dim3((pbaTexHeight + block.x - 1) / block.x, m2);
    kernelProximatePoints<<<grid, block>>>(pbaTextures[0], pbaTexHeight, pbaTexWidth / m2, pbaTexObjTransposed);

    kernelCreateForwardPointers<<<grid, block>>>(pbaTextures[0], pbaTexHeight, pbaTexWidth / m2, pbaTexObj0);

    // Repeatly merging two bands into one
    for (int noBand = m2; noBand > 1; noBand /= 2) {
        grid = dim3((pbaTexHeight + block.x - 1) / block.x, noBand / 2);
        kernelMergeBands<<<grid, block>>>(pbaTextures[0], pbaTexHeight, pbaTexWidth / noBand, pbaTexObjTransposed,
                                          pbaTexObj0);
    }

    // Replace the forward link with the X coordinate of the seed to remove
    // the need of looking at the other texture. We need it for coloring.
    grid = dim3((pbaTexHeight + block.x - 1) / block.x, pbaTexWidth);
    kernelDoubleToSingleList<<<grid, block>>>(pbaTextures[0], pbaTexHeight, pbaTexObjTransposed, pbaTexObj0);
}

// Phase 3 of PBA. m3 must divides texture size
void pba2DPhase3(int m3) {
    dim3 block = dim3(BLOCKSIZE / m3, m3);
    dim3 grid = dim3(pbaTexHeight / block.x);

    kernelColor<<<grid, block>>>(pbaTransposed, pbaTexHeight, pbaTexWidth, pbaTexObj0);
}

void pba2DCompute(int floodBand, int maurerBand, int colorBand) {
    // Vertical sweep
    pba2DPhase1(floodBand);

    pba2DTranspose(pbaTransposed, pbaTextures[1], pbaTexWidth, pbaTexHeight);

    // Horizontal coloring
    pba2DPhase2(maurerBand);

    // Color the rows.
    pba2DPhase3(colorBand);

    pba2DTranspose(pbaTextures[1], pbaTransposed, pbaTexHeight, pbaTexWidth);
}

void pba2DSoftShadowEDT(float shadowIntensity) {
    const int totalPixels = pbaOrigWidth * pbaOrigHeight;
    pba2DSoftShadowEDTKernel<<<(totalPixels + 511) / 512, 512>>>(pbaTextures[1], GPUNormalizedEDTImage, pbaOrigWidth,
                                                                 pbaOrigHeight, pbaTexWidth, shadowIntensity,
                                                                 pbaTexImage, pbaTexGlobalPosition);
    cudaMemcpy2DToArray(arrayDevice[0], 0, 0, GPUNormalizedEDTImage, pbaOrigWidth * 4 * sizeof(float),
                        pbaOrigWidth * 4 * sizeof(float), pbaOrigHeight, cudaMemcpyDeviceToDevice);
}

// Compute 2D Voronoi diagram for hard shadow mapping
void pba2DVoronoiDiagram(int floodBand, int maurerBand, int colorBand) {
    // Initialization
    pba2DInitializeHardShadowInput();

    // Computation
    pba2DCompute(floodBand, maurerBand, colorBand);
}

// Compute 2D Voronoi diagram and EDT for soft shadow mapping
void pba2DSoftShadowVoronoiDiagram(int floodBand, int maurerBand, int colorBand, float shadowIntensity) {
    // Initialize sites
    pba2DInitializeSoftShadowInput(0.0f);

    // Compute umbra EDT
    pba2DCompute(floodBand, maurerBand, colorBand);

    // Copy back to an umbra EDT image
    pba2DSoftShadowEDT(shadowIntensity);
}

void pbaCudaBindTexture(cudaGraphicsResource_t *resource) {
    cudaGraphicsMapResources(2, resource);

    cudaGraphicsSubResourceGetMappedArray(&arrayDevice[0], resource[0], 0, 0);
    pbaTexImage = createArrayTextureObject(arrayDevice[0]);

    cudaGraphicsSubResourceGetMappedArray(&arrayDevice[1], resource[1], 0, 0);
    pbaTexGlobalPosition = createArrayTextureObject(arrayDevice[1]);
}

void pbaCudaUnbindTexture(cudaGraphicsResource_t *resource) {
    destroyTextureObjects(pbaTexImage, pbaTexGlobalPosition);
    cudaGraphicsUnmapResources(2, resource);
}

void pbaNormalizeEDT(float *normalizedEDTImage, float penumbraSize, float shadowIntensity) {
    const int totalPixels = pbaOrigWidth * pbaOrigHeight;
    pbaNormalizeHardShadowEDT<<<(totalPixels + 511) / 512, 512>>>(pbaTextures[1], normalizedEDTImage, penumbraSize,
                                                                  pbaOrigWidth, pbaOrigHeight, pbaTexWidth,
                                                                  shadowIntensity, pbaTexImage, pbaTexGlobalPosition);
    cudaMemcpy2DToArray(arrayDevice[0], 0, 0, normalizedEDTImage, pbaOrigWidth * 4 * sizeof(float),
                        pbaOrigWidth * 4 * sizeof(float), pbaOrigHeight, cudaMemcpyDeviceToDevice);
}
