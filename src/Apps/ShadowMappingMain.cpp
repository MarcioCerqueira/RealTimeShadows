#include <cstdint>
#include <stdlib.h>
#include <string.h>
#include <GL/glew.h>
#include <GL/glut.h>
#include <stdio.h>
#include <opencv2/opencv.hpp>
#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#include "Viewers/MyGLTextureViewer.h"
#include "Viewers/MyGLGeometryViewer.h"
#include "Viewers/shader.h"
#include "Viewers/ShadowParams.h"
#include "IO/SceneLoader.h"
#include "Apps/AppUtils.h"
#include "EDT/pba2D.h"
#include "Scene/Mesh.h"
#include "Filter.h"
#include <time.h>

#ifdef _WIN32
extern "C" {
	__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}
#endif

enum : std::uint8_t
{
	SHADOW_MAP_DEPTH = 0,
	SHADOW_MAP_COLOR = 1,
	FILTER_X_MAP_DEPTH = 2,
	FILTER_X_MAP_COLOR = 3,
	FILTER_Y_MAP_DEPTH = 4,
	FILTER_Y_MAP_COLOR = 5,
	GBUFFER_MAP_DEPTH = 6,
	VERTEX_MAP_COLOR = 7,
	NORMAL_MAP_COLOR = 8,
	TEXTURE_MAP_COLOR = 9,
	HARD_SHADOW_DEPTH = 10,
	HARD_SHADOW_COLOR = 11,
	POSITION_MAP_COLOR = 12
};

enum : std::uint8_t
{
	SCENE_SHADER = 0,
	SHADOW_MAPPING_SHADER = 1,
	MOMENTS_SHADER = 2,
	EXPONENTIAL_SHADER = 3,
	EXPONENTIAL_MOMENT_SHADER = 4,
	GAUSSIAN_FILTER_SHADER = 5,
	LOG_GAUSSIAN_FILTER_SHADER = 6,
	MEAN_FILTER_SHADER = 7,
	MORPHOLOGY_FILTER_SHADER = 8,
	CONSERVATIVE_RBSM_SHADER = 9,
	NON_CONSERVATIVE_RBSM_SHADER = 10,
	FILTERED_RBSM_SHADER = 11,
	GBUFFER_SHADER = 12,
	PHONG_SHADING_SHADER = 13
};

enum : std::uint8_t
{
	SHADOW_FRAMEBUFFER = 0,
	FILTER_X_FRAMEBUFFER = 1,
	FILTER_Y_FRAMEBUFFER = 2,
	GBUFFER_FRAMEBUFFER = 3,
	HARD_SHADOW_FRAMEBUFFER = 4
};

//Window size
int windowWidth = 1024;
int windowHeight = 1024;

AppOptions appOptions;
OffscreenTarget offscreenTarget;
GLuint outputFBO = 0;
bool offscreenDone = false;
int offscreenExitCode = 0;

int shadowMapWidth = 512 * 4;
int shadowMapHeight = 512 * 4;

//  The number of frames
int frameCount = 0;
float fps = 0;
int currentTime = 0, previousTime = 0;
char fileName[1000];

MyGLTextureViewer myGLTextureViewer;
MyGLGeometryViewer myGLGeometryViewer;
ShadowParams shadowParams;

Mesh *scene;
SceneLoader *sceneLoader;
Filter *gaussianFilter;

GLuint textures[20];
GLuint sceneVBO[5];
GLuint sceneTextures[4];
GLuint frameBuffer[10];

glm::vec3 cameraEye;
glm::vec3 cameraAt;
glm::vec3 cameraUp;
glm::vec3 lightEye;
glm::vec3 lightAt;
glm::vec3 lightUp;
glm::mat4 lightMVP;	
glm::mat4 lightMV;
glm::mat4 lightP;

GLuint ProgramObject = 0;
GLuint VertexShaderObject = 0;
GLuint FragmentShaderObject = 0;
GLuint shaderVS, shaderFS, shaderProg[30];
GLint  linked;

float translationVector[3] = {0.0f, 0.0f, 0.0f};
float lightTranslationVector[3] = {0.0f, 0.0f, 0.0f};
float rotationAngles[3] = {0.0f, 0.0f, 0.0f};

bool translationOn = false;
bool lightTranslationOn = false;
bool rotationOn = false;
bool changeKernelSizeOn = false;
bool changePenumbraSizeOn = false;
bool animationOn = false;
bool cameraOn = false;
bool shadowIntensityOn = false;
bool stop = false;
bool temp = false;
int vel = 1;
float animation = -1800;

//Euclidean Distance Transform
cudaGraphicsResource_t CUDAGraphicsResource[3];
float *GPUNormalizedEDTImage;

double cpu_time(void)
{

	double value;
	value = (double) clock () / (double) CLOCKS_PER_SEC;
	return value;

}

void reshape(int w, int h)
{
	if (appOptions.offscreen)
		return;
	
	windowWidth = w;
	windowHeight = h;

}

void displayScene()
{

	glm::mat4 projection = myGLGeometryViewer.getProjectionMatrix();
	glm::mat4 view = myGLGeometryViewer.getViewMatrix();
	glm::mat4 model = myGLGeometryViewer.getModelMatrix();
	
	model *= glm::translate(glm::vec3(translationVector[0], translationVector[1], translationVector[2]));
	model *= glm::rotate(rotationAngles[0], glm::vec3(1, 0, 0));
	model *= glm::rotate(rotationAngles[1], glm::vec3(0, 1, 0));
	model *= glm::rotate(rotationAngles[2], glm::vec3(0, 0, 1));

	myGLGeometryViewer.setProjectionMatrix(projection);
	myGLGeometryViewer.setViewMatrix(view);
	myGLGeometryViewer.setModelMatrix(model);
	myGLGeometryViewer.configurePhong(lightEye, cameraEye);
	
	//glColor3f(0.0, 1.0, 0.0);
	myGLGeometryViewer.loadVBOs(sceneVBO, scene);
	myGLGeometryViewer.drawMesh(sceneVBO, scene->getIndicesSize(), scene->getTextureCoordsSize(), scene->getColorsSize(), scene->textureFromImage(), sceneTextures, 
		scene->getNumberOfTextures());

}

void updateLight()
{

	lightEye[0] = sceneLoader->getLightPosition()[0] + lightTranslationVector[0];
	lightEye[1] = sceneLoader->getLightPosition()[1] + lightTranslationVector[1];
	lightEye[2] = sceneLoader->getLightPosition()[2] + lightTranslationVector[2];

	if(animationOn)
		lightEye = glm::mat3(glm::rotate((float)animation/10, glm::vec3(0, 1, 0))) * lightEye;

}

void displaySceneFromLightPOV()
{

	glViewport(0, 0, shadowMapWidth, shadowMapHeight);
	
	updateLight();
	
	if(shadowParams.VSM || shadowParams.MSM) {
		glUseProgram(shaderProg[MOMENTS_SHADER]);
		myGLGeometryViewer.setShaderProg(shaderProg[MOMENTS_SHADER]);
		myGLGeometryViewer.configureMoments(shadowParams);
		myGLGeometryViewer.configureLinearization();
	} else if(shadowParams.ESM) {
		glUseProgram(shaderProg[EXPONENTIAL_SHADER]);
		myGLGeometryViewer.setShaderProg(shaderProg[EXPONENTIAL_SHADER]);
		myGLGeometryViewer.configureLinearization();
	} else if(shadowParams.EVSM) {
		glUseProgram(shaderProg[EXPONENTIAL_MOMENT_SHADER]);
		myGLGeometryViewer.setShaderProg(shaderProg[EXPONENTIAL_MOMENT_SHADER]);
		myGLGeometryViewer.configureLinearization();		
	} else {
		glUseProgram(shaderProg[SCENE_SHADER]);
		myGLGeometryViewer.setShaderProg(shaderProg[SCENE_SHADER]);
	}

	glPolygonOffset(4.0f, 20.0f);
	glEnable(GL_POLYGON_OFFSET_FILL);
	
	myGLGeometryViewer.setEye(lightEye);
	myGLGeometryViewer.setLook(lightAt);
	myGLGeometryViewer.setUp(lightUp);
	myGLGeometryViewer.configureAmbient(shadowMapWidth, shadowMapHeight);
	myGLGeometryViewer.setIsCameraViewpoint(false);

	glm::mat4 projection = myGLGeometryViewer.getProjectionMatrix();
	glm::mat4 view = myGLGeometryViewer.getViewMatrix();
	glm::mat4 model = myGLGeometryViewer.getModelMatrix();
	
	model *= glm::translate(glm::vec3(translationVector[0], translationVector[1], translationVector[2]));
	model *= glm::rotate(rotationAngles[0], glm::vec3(1, 0, 0));
	model *= glm::rotate(rotationAngles[1], glm::vec3(0, 1, 0));
	model *= glm::rotate(rotationAngles[2], glm::vec3(0, 0, 1));

	lightMVP = projection * view * model;
	lightMV = view * model;
	lightP = projection;

	displayScene();
	glUseProgram(0);

	glDisable(GL_CULL_FACE);
	glDisable(GL_POLYGON_OFFSET_FILL);

}

void displaySceneFromCameraPOV(GLuint shader)
{

	glViewport(0, 0, windowWidth, windowHeight);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	
	updateLight();
	lightEye = glm::mat3(glm::rotate((float)180.0, glm::vec3(0, 1, 0))) * lightEye;

	glUseProgram(shader);
	myGLGeometryViewer.setShaderProg(shader);
	shadowParams.lightMVP = lightMVP;
	shadowParams.lightMV = lightMV;
	shadowParams.lightP = lightP;
	myGLGeometryViewer.setEye(cameraEye);
	myGLGeometryViewer.setLook(cameraAt);
	myGLGeometryViewer.setUp(cameraUp);
	myGLGeometryViewer.configureAmbient(windowWidth, windowHeight);
	myGLGeometryViewer.configureShadow(shadowParams);
	myGLGeometryViewer.setIsCameraViewpoint(true);

	displayScene();
	glUseProgram(0);

}

void displaySceneFromGBuffer(GLuint shader)
{

	glViewport(0, 0, windowWidth, windowHeight);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	
	updateLight();
	lightEye = glm::mat3(glm::rotate((float)180.0, glm::vec3(0, 1, 0))) * lightEye;

	glUseProgram(shader);
	myGLGeometryViewer.setShaderProg(shader);
	myGLTextureViewer.setShaderProg(shader);

	if(shadowParams.useHardShadowMap) shadowParams.hardShadowMap = textures[HARD_SHADOW_COLOR];
	if(shadowParams.VSM || shadowParams.ESM || shadowParams.EVSM || shadowParams.MSM) shadowParams.shadowMap = textures[FILTER_Y_MAP_COLOR];
	else shadowParams.shadowMap = textures[SHADOW_MAP_DEPTH];
	shadowParams.vertexMap = textures[VERTEX_MAP_COLOR];
	shadowParams.normalMap = textures[NORMAL_MAP_COLOR];
	shadowParams.colorMap = textures[TEXTURE_MAP_COLOR];
	shadowParams.kernelOrder = gaussianFilter->getOrder();
	shadowParams.lightMVP = lightMVP;
	shadowParams.lightMV = lightMV;
	shadowParams.lightP = lightP;
	myGLGeometryViewer.setEye(cameraEye);
	myGLGeometryViewer.setLook(cameraAt);
	myGLGeometryViewer.setUp(cameraUp);
	myGLGeometryViewer.configureAmbient(windowWidth, windowHeight);
	myGLGeometryViewer.configureGBuffer(shadowParams);
	if(shadowParams.SMSR || shadowParams.RSMSS || shadowParams.RPCFPlusSMSR || shadowParams.RPCFPlusRSMSS || shadowParams.EDTSM)
		myGLGeometryViewer.configureRevectorization(shadowParams, windowWidth, windowHeight);
	else
		myGLGeometryViewer.configureShadow(shadowParams);
	myGLGeometryViewer.setIsCameraViewpoint(true);

	glm::mat4 model = myGLGeometryViewer.getModelMatrix();
	
	model *= glm::translate(glm::vec3(translationVector[0], translationVector[1], translationVector[2]));
	model *= glm::rotate(rotationAngles[0], glm::vec3(1, 0, 0));
	model *= glm::rotate(rotationAngles[1], glm::vec3(0, 1, 0));
	model *= glm::rotate(rotationAngles[2], glm::vec3(0, 0, 1));

	myGLGeometryViewer.setModelMatrix(model);
	myGLGeometryViewer.configurePhong(lightEye, cameraEye);
	myGLTextureViewer.drawTextureQuad();
	glUseProgram(0);

}

void renderShadowMap() 
{

	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	displaySceneFromLightPOV();
	glBindFramebuffer(GL_FRAMEBUFFER, 0);	

}

void renderGBuffer()
{

	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	displaySceneFromCameraPOV(shaderProg[GBUFFER_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

}

void filterShadowMap()
{

	if(shadowParams.VSM || shadowParams.MSM || shadowParams.EVSM) myGLTextureViewer.setShaderProg(shaderProg[GAUSSIAN_FILTER_SHADER]);
	else myGLTextureViewer.setShaderProg(shaderProg[LOG_GAUSSIAN_FILTER_SHADER]);
		
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[FILTER_X_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glViewport(0, 0, windowWidth, windowHeight);
	myGLTextureViewer.configureSeparableFilter(gaussianFilter->getOrder(), gaussianFilter->getKernel(), true, false);
	myGLTextureViewer.drawTextureOnShader(textures[SHADOW_MAP_COLOR], windowWidth, windowHeight, true);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);		
		
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[FILTER_Y_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glViewport(0, 0, windowWidth, windowHeight);
	myGLTextureViewer.configureSeparableFilter(gaussianFilter->getOrder(), gaussianFilter->getKernel(), false, true);
	myGLTextureViewer.drawTextureOnShader(textures[FILTER_X_MAP_COLOR], windowWidth, windowHeight, true);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);		
		
	//we must build the mip-map version of the final blurred map in order to VSM run correctly
	glBindTexture(GL_TEXTURE_2D, textures[FILTER_Y_MAP_COLOR]);
	glGenerateMipmap(GL_TEXTURE_2D);

}

void computeHardShadows() 
{
	
	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);	
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	if(shadowParams.SMSR || shadowParams.RPCFPlusSMSR || shadowParams.EDTSM) {
		if(shadowParams.conservative) displaySceneFromGBuffer(shaderProg[CONSERVATIVE_RBSM_SHADER]);
		else displaySceneFromGBuffer(shaderProg[NON_CONSERVATIVE_RBSM_SHADER]);
	}
	else if(shadowParams.RSMSS || shadowParams.RPCFPlusRSMSS) displaySceneFromGBuffer(shaderProg[FILTERED_RBSM_SHADER]);
	else displaySceneFromGBuffer(shaderProg[SHADOW_MAPPING_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
}

void filterHardShadowsUsingEDT()
{
	
	pbaCudaBindTexture(CUDAGraphicsResource);
	pba2DVoronoiDiagram(16, 16, 16);
	pbaNormalizeEDT(GPUNormalizedEDTImage, shadowParams.penumbraSize/5.0, shadowParams.shadowIntensity);
	pbaCudaUnbindTexture(CUDAGraphicsResource);
	
	//Remove skeleton artifacts using screen-space Gaussian blur
	myGLTextureViewer.setShaderProg(shaderProg[MEAN_FILTER_SHADER]);
	myGLGeometryViewer.setShaderProg(shaderProg[MEAN_FILTER_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[FILTER_X_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glViewport(0, 0, windowWidth, windowHeight);
	myGLTextureViewer.configureSeparableFilter(gaussianFilter->getOrder(), true, false, shadowParams.shadowIntensity);
	myGLGeometryViewer.configurePhong(lightEye, cameraEye);
	myGLGeometryViewer.configureGBuffer(shadowParams);
	myGLGeometryViewer.configureLinearization();
	myGLTextureViewer.drawTextureOnShader(textures[HARD_SHADOW_COLOR], windowWidth, windowHeight, true);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glViewport(0, 0, windowWidth, windowHeight);
	myGLTextureViewer.configureSeparableFilter(gaussianFilter->getOrder(), false, true, shadowParams.shadowIntensity);
	myGLGeometryViewer.configurePhong(lightEye, cameraEye);
	myGLGeometryViewer.configureGBuffer(shadowParams);
	myGLGeometryViewer.configureLinearization();
	myGLTextureViewer.drawTextureOnShader(textures[FILTER_X_MAP_COLOR], windowWidth, windowHeight, true);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
}

void shadeScene()
{

	shadowParams.useHardShadowMap = true;
	glBindFramebuffer(GL_FRAMEBUFFER, outputFBO);
	glClearColor(0.63f, 0.82f, 0.96f, 1.0);
	displaySceneFromGBuffer(shaderProg[PHONG_SHADING_SHADER]);
	shadowParams.useHardShadowMap = false;

}

void display()
{
	beginFrameTiming(appOptions);

	renderShadowMap();
	if(shadowParams.VSM || shadowParams.ESM || shadowParams.EVSM || shadowParams.MSM) filterShadowMap();
	renderGBuffer();
	computeHardShadows();
	if(shadowParams.EDTSM) filterHardShadowsUsingEDT();
	shadeScene();
	
	FrameCaptureResult captureResult = endFrameAndMaybeCapture(appOptions, windowWidth, windowHeight, outputFBO);
	if (appOptions.offscreen) {
		if (captureResult != FrameCaptureResult::Continue) {
			offscreenDone = true;
			offscreenExitCode = (captureResult == FrameCaptureResult::Captured) ? 0 : 1;
		}
		return;
	}
	glutSwapBuffers();
	glutPostRedisplay();

}

void idle()
{
	
	calculateFPS(frameCount, currentTime, previousTime, fps);

	if(animationOn) {
		if(!stop)
			animation += 6;
		if(animation == 1800)
			animation = -1800;
	}

}	

void resetShadowParams()
{
	
	shadowParams.bilinearPCF = false;
	shadowParams.tricubicPCF = false;
	shadowParams.VSM = false;
	shadowParams.ESM = false;
	shadowParams.EVSM = false;
	shadowParams.MSM = false;
	shadowParams.naive = false;
	shadowParams.SMSR = false;
	shadowParams.RPCFPlusSMSR = false;
	shadowParams.RPCFPlusRSMSS = false;
	shadowParams.RSMSS = false;
	shadowParams.EDTSM = false;

}

void keyboard(unsigned char key, int x, int y) 
{

	switch(key) {
	case 27:
		exit(0);
		break;
	default:
		break;
	}

}

void specialKeyboard(int key, int x, int y)
{

	float temp;
	switch(key) {
	case GLUT_KEY_UP:
		if(cameraOn) {
			if(translationOn) {
				cameraEye[1] += vel;
				cameraAt[1] += vel;
			}
			if(rotationOn) {
				temp = cameraAt[2];
				cameraAt = glm::mat3(glm::rotate((float)5 * vel, glm::vec3(1.0, 0.0, 0.0))) * cameraAt;
				cameraAt[2] = temp;
				cameraUp = glm::mat3(glm::rotate((float)5 * vel, glm::vec3(1.0, 0.0, 0.0))) * glm::vec3(0.0, 1.0, 0.0);
			}
		} else {
			if(translationOn)
				translationVector[1] += vel;
			if(rotationOn)
				rotationAngles[1] += 5 * vel;
		}
		if(lightTranslationOn)
			lightTranslationVector[1] += 5 * vel;
		if(shadowIntensityOn)
			shadowParams.shadowIntensity += 0.05;
		if(changeKernelSizeOn)
			gaussianFilter->buildGaussianKernel(gaussianFilter->getOrder() + 2);
		if(changePenumbraSizeOn)
			shadowParams.penumbraSize++;
		break;
	case GLUT_KEY_DOWN:
		if(cameraOn) {
			if(translationOn) {
				cameraEye[1] -= vel;
				cameraAt[1] -= vel;
			}
			if(rotationOn) {
				temp = cameraAt[2];
				cameraAt = glm::mat3(glm::rotate((float)-5 * vel, glm::vec3(1.0, 0.0, 0.0))) * cameraAt;
				cameraAt[2] = temp;
				cameraUp = glm::mat3(glm::rotate((float)-5 * vel, glm::vec3(1.0, 0.0, 0.0))) * glm::vec3(0.0, 1.0, 0.0);
			}
		} else {
			if(translationOn)
				translationVector[1] -= vel;
			if(rotationOn)
				rotationAngles[1] -= 5 * vel;
		}
		if(lightTranslationOn)
			lightTranslationVector[1] -= 5 * vel;
		if(shadowIntensityOn)
			shadowParams.shadowIntensity -= 0.05;
		if(changeKernelSizeOn) {
			if(gaussianFilter->getOrder() > 3)
				gaussianFilter->buildGaussianKernel(gaussianFilter->getOrder() - 2);
		}
		if(changePenumbraSizeOn) {
			if(shadowParams.penumbraSize > 1)
				shadowParams.penumbraSize--;
		}
		break;
	case GLUT_KEY_LEFT:
		if(cameraOn) {
			if(translationOn) {
				cameraEye[0] -= vel;
				cameraAt[0] -= vel;
			}   
			if(rotationOn) {
				temp = cameraAt[2];
				cameraAt = glm::mat3(glm::rotate((float)-5 * vel, glm::vec3(0.0, 1.0, 0.0))) * cameraAt;
				cameraAt[2] = temp;
				cameraUp = glm::mat3(glm::rotate((float)-5 * vel, glm::vec3(0.0, 1.0, 0.0))) * glm::vec3(0.0, 1.0, 0.0);
			}
		} else {
			if(translationOn)
				translationVector[0] -= vel;
			if(rotationOn)
				rotationAngles[0] -= 5 * vel;
		}
		if(lightTranslationOn)
			lightTranslationVector[0] -= 5 * vel;
		break;
	case GLUT_KEY_RIGHT:
		if(cameraOn) {
			if(translationOn) {
				cameraEye[0] += vel;
				cameraAt[0] += vel;
			}
			if(rotationOn) {
				temp = cameraAt[2];
				cameraAt = glm::mat3(glm::rotate((float)5 * vel, glm::vec3(0.0, 1.0, 0.0))) * cameraAt;
				cameraAt[2] = temp;
				cameraUp = glm::mat3(glm::rotate((float)5 * vel, glm::vec3(0.0, 1.0, 0.0))) * glm::vec3(0.0, 1.0, 0.0);
			}
		} else {
			if(translationOn)
				translationVector[0] += vel;
			if(rotationOn)
				rotationAngles[0] += 5 * vel;
		}
		if(lightTranslationOn)
			lightTranslationVector[0] += 5 * vel;
		break;
	case GLUT_KEY_PAGE_UP:
		if(cameraOn) {
			if(translationOn) {
				cameraEye[2] += vel;
				cameraAt[2] += vel;
			}
			if(rotationOn) {
				cameraAt = glm::mat3(glm::rotate((float)5 * vel, glm::vec3(0.0, 0.0, 1.0))) * cameraAt;
				cameraUp = glm::mat3(glm::rotate((float)5 * vel, glm::vec3(0.0, 0.0, 1.0))) * glm::vec3(0.0, 1.0, 0.0);
			}
		} else {
			if(translationOn)
				translationVector[2] += vel;
			if(rotationOn)
				rotationAngles[2] += 5 * vel;
		}
		if(lightTranslationOn)
			lightTranslationVector[2] += 5 * vel;
		break;
	case GLUT_KEY_PAGE_DOWN:
		if(cameraOn) {
			if(translationOn) {
				cameraEye[2] -= vel;
				cameraAt[2] -= vel;
			}
			if(rotationOn) {
				cameraAt = glm::mat3(glm::rotate((float)-5 * vel, glm::vec3(0.0, 0.0, 1.0))) * cameraAt;
				cameraUp = glm::mat3(glm::rotate((float)-5 * vel, glm::vec3(0.0, 0.0, 1.0))) * glm::vec3(0.0, 1.0, 0.0);
			}
		} else {
			if(translationOn)
				translationVector[2] -= vel;
			if(rotationOn)
				rotationAngles[2] -= 5 * vel;
		}
		if(lightTranslationOn)
			lightTranslationVector[2] -= 5 * vel;
		break;
	default:
		break;
	}

}

void shadowFilteringMenu(int id) {

	switch(id)
	{
		case 0:
			resetShadowParams();
			shadowParams.bilinearPCF = true;
			break;
		case 1:
			resetShadowParams();
			shadowParams.tricubicPCF = true;
			break;
		case 2:
			resetShadowParams();
			shadowParams.VSM = true;
			break;
		case 3:
			resetShadowParams();
			shadowParams.ESM = true;
			break;
		case 4:
			resetShadowParams();
			shadowParams.EVSM = true;
			break;
		case 5:
			resetShadowParams();
			shadowParams.MSM = true;
			break;
		default:
			break;
	}

}

void shadowRevectorizationBasedFilteringMenu(int id) {

	switch(id)
	{
		case 0:
			resetShadowParams();
			shadowParams.SMSR = true;
			shadowParams.conservative = true;
			break;
		case 1:
			resetShadowParams();
			shadowParams.SMSR = true;
			shadowParams.conservative = false;
			break;
		case 2:
			resetShadowParams();
			shadowParams.RSMSS = true;
			break;
		case 3:
			resetShadowParams();
			shadowParams.RPCFPlusSMSR = true;
			break;
		case 4:
			resetShadowParams();
			shadowParams.RPCFPlusRSMSS = true;
			break;
		case 5:
			resetShadowParams();
			shadowParams.EDTSM = true;
			break;
		default:
			break;
	}
}

void transformationMenu(int id) {

	switch(id)
	{
		case 0:
			translationOn = true;
			rotationOn = false;
			break;
		case 1:
			rotationOn = true;
			translationOn = false;
			break;
		case 2:
			lightTranslationOn = !lightTranslationOn;
			translationOn = false;
			break;
		case 3:
			cameraOn = !cameraOn;
			break;
		default:
			break;
	}

}

void otherFunctionsMenu(int id) {

	switch(id)
	{
		case 0:
			if(animationOn) {
				stop = true;
				std::cout << animation << '\n';
			} else
				animationOn = !animationOn;
			break;
		case 1:
			shadowIntensityOn = !shadowIntensityOn;
			break;
		case 2:
			changeKernelSizeOn = !changeKernelSizeOn;
			break;
		case 3:
			changePenumbraSizeOn = !changePenumbraSizeOn;
			break;
		case 4:
			printf("LightPosition: %f %f %f\n", lightEye[0], lightEye[1], lightEye[2]);
			printf("LightAt: %f %f %f\n", lightAt[0], lightAt[1], lightAt[2]);
			printf("CameraPosition: %f %f %f\n", cameraEye[0], cameraEye[1], cameraEye[2]);
			printf("CameraAt: %f %f %f\n", cameraAt[0], cameraAt[1], cameraAt[2]);
			printf("Global Translation: %f %f %f\n", translationVector[0], translationVector[1], translationVector[2]);
			printf("Global Rotation: %f %f %f\n", rotationAngles[0], rotationAngles[1], rotationAngles[2]);
			break;
		default:
			break;
	}

}

void mainMenu(int id) {

	switch(id)
	{
		case 0:
			resetShadowParams();
			shadowParams.naive = true;
		break;
		default:
			break;
	}

}

void createMenu() {

	GLint shadowFilteringMenuID, shadowRevectorizationBasedFilteringMenuID, transformationMenuID, otherFunctionsMenuID;

	shadowFilteringMenuID = glutCreateMenu(shadowFilteringMenu);
		glutAddMenuEntry("Bilinear Percentage-Closer Filtering", 0);
		glutAddMenuEntry("Tricubic Percentage-Closer Filtering", 1);
		glutAddMenuEntry("Variance Shadow Mapping", 2);
		glutAddMenuEntry("Exponential Shadow Mapping", 3);
		glutAddMenuEntry("Exponential Variance Shadow Mapping", 4);
		glutAddMenuEntry("Moment Shadow Mapping", 5);

	shadowRevectorizationBasedFilteringMenuID = glutCreateMenu(shadowRevectorizationBasedFilteringMenu);
		glutAddMenuEntry("Conservative Revectorization-based Shadow Mapping", 0);
		glutAddMenuEntry("Non-Conservative Revectorization-based Shadow Mapping", 1);
		glutAddMenuEntry("Revectorization-based Filtering (1D)", 2);
		glutAddMenuEntry("Revectorization-based Percentage-Closer Filtering (v. 1)", 3);
		glutAddMenuEntry("Revectorization-based Percentage-Closer Filtering (v. 2)", 4);
		glutAddMenuEntry("Euclidean Distance Transform Shadow Mapping", 5);

	transformationMenuID = glutCreateMenu(transformationMenu);
		glutAddMenuEntry("Translation", 0);
		glutAddMenuEntry("Rotation", 1);
		glutAddMenuEntry("Light Translation [On/Off]", 2);
		glutAddMenuEntry("Camera Movement [On/Off]", 3);

	otherFunctionsMenuID = glutCreateMenu(otherFunctionsMenu);
		glutAddMenuEntry("Animation [On/Off]", 0);
		glutAddMenuEntry("Shadow Intensity [On/Off]", 1);
		glutAddMenuEntry("Change Kernel Size [On/Off]", 2);
		glutAddMenuEntry("Change Penumbra Size [On/Off]", 3);
		glutAddMenuEntry("Print Data", 4);
		
	glutCreateMenu(mainMenu);
		glutAddMenuEntry("Shadow Mapping", 0);
		glutAddSubMenu("Shadow Filtering", shadowFilteringMenuID);
		glutAddSubMenu("RBSM", shadowRevectorizationBasedFilteringMenuID);
		glutAddSubMenu("Transformation", transformationMenuID);
		glutAddSubMenu("Other Functions", otherFunctionsMenuID);
		glutAttachMenu(GLUT_RIGHT_BUTTON);

}

void initGL(const char *configurationFile) {

	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glShadeModel(GL_SMOOTH);
	glPixelStorei(GL_UNPACK_ALIGNMENT, 1);  

	if(textures[0] == 0)
		glGenTextures(20, textures);
	if(frameBuffer[0] == 0)
		glGenFramebuffers(10, frameBuffer);
	if(sceneVBO[0] == 0)
		glGenBuffers(5, sceneVBO);
	if(sceneTextures[0] == 0)
		glGenTextures(4, sceneTextures);

	scene = new Mesh();
	sceneLoader = new SceneLoader(configurationFile, scene);
	sceneLoader->load();

	gaussianFilter = new Filter();
	gaussianFilter->buildGaussianKernel(7);

	float centroid[3];
	scene->computeCentroid(centroid);
	cameraEye[0] = sceneLoader->getCameraPosition()[0]; cameraEye[1] = sceneLoader->getCameraPosition()[1]; cameraEye[2] = sceneLoader->getCameraPosition()[2];
	cameraAt[0] = sceneLoader->getCameraAt()[0]; cameraAt[1] = sceneLoader->getCameraAt()[1]; cameraAt[2] = sceneLoader->getCameraAt()[2];
	lightAt[0] = sceneLoader->getLightAt()[0]; lightAt[1] = sceneLoader->getLightAt()[1]; lightAt[2] = sceneLoader->getLightAt()[2];
	cameraUp[0] = 0.0; cameraUp[1] = 0.0; cameraUp[2] = 1.0;
	lightUp[0] = 0.0; lightUp[1] = 0.0; lightUp[2] = 1.0;

	shadowParams.shadowMapWidth = shadowMapWidth;
	shadowParams.shadowMapHeight = shadowMapHeight;
	shadowParams.penumbraSize = 1;
	shadowParams.maxSearch = 16;
	shadowParams.depthThreshold = sceneLoader->getDepthThreshold();
	resetShadowParams();
	shadowParams.naive = true;
	shadowParams.conservative = false;
	shadowParams.shadowIntensity = 0.25;
	
	myGLTextureViewer.loadQuad();
	if (!appOptions.offscreen)
		createMenu();

	if(scene->textureFromImage())
		for(int num = 0; num < scene->getNumberOfTextures(); num++)
			myGLTextureViewer.loadRGBTexture(scene->getTexture()[num]->getData(), sceneTextures, num, scene->getTexture()[num]->getWidth(), scene->getTexture()[num]->getHeight());
	
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, SHADOW_MAP_COLOR, shadowMapWidth, shadowMapHeight);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, FILTER_X_MAP_COLOR, windowWidth, windowHeight);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, FILTER_Y_MAP_COLOR, windowWidth, windowHeight);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, VERTEX_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, NORMAL_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, TEXTURE_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, HARD_SHADOW_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, POSITION_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, SHADOW_MAP_DEPTH, shadowMapWidth, shadowMapHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, FILTER_X_MAP_DEPTH, windowWidth, windowHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, FILTER_Y_MAP_DEPTH, windowWidth, windowHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, GBUFFER_MAP_DEPTH, windowWidth, windowHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, HARD_SHADOW_DEPTH, windowWidth, windowHeight);
	
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[SHADOW_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[SHADOW_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	if(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
		printf("FBO OK\n");

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[FILTER_X_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[FILTER_X_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[FILTER_X_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	if(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
		printf("FBO OK\n");

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[FILTER_Y_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[FILTER_Y_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[FILTER_Y_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	if(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
		printf("FBO OK\n");

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[GBUFFER_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[VERTEX_MAP_COLOR], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[NORMAL_MAP_COLOR], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, textures[TEXTURE_MAP_COLOR], 0);
	GLenum GBufferTemp[3];
	GBufferTemp[0] = GL_COLOR_ATTACHMENT0;
	GBufferTemp[1] = GL_COLOR_ATTACHMENT1;
	GBufferTemp[2] = GL_COLOR_ATTACHMENT2;
	glDrawBuffers(3, GBufferTemp);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[HARD_SHADOW_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[HARD_SHADOW_COLOR], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[POSITION_MAP_COLOR], 0);
	GLenum ShadowBufferTemp[2];
	ShadowBufferTemp[0] = GL_COLOR_ATTACHMENT0;
	ShadowBufferTemp[1] = GL_COLOR_ATTACHMENT1;
	glDrawBuffers(2, ShadowBufferTemp);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	if(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
		printf("FBO OK\n");

	cudaSetDevice(0);
	cudaGraphicsGLRegisterImage( &CUDAGraphicsResource[0], textures[HARD_SHADOW_COLOR], GL_TEXTURE_2D, 0);
	cudaGraphicsGLRegisterImage( &CUDAGraphicsResource[1], textures[POSITION_MAP_COLOR], GL_TEXTURE_2D, 0);
	cudaGraphicsGLRegisterImage( &CUDAGraphicsResource[2], textures[VERTEX_MAP_COLOR], GL_TEXTURE_2D, 0);

	pba2DInitialization(windowWidth, windowHeight);
	cudaMalloc((void**)&GPUNormalizedEDTImage, windowWidth * windowHeight * 4 * sizeof(float));
	
}

static bool selectTechnique(const char *name) {
	if (name == nullptr) {
		return true;
	}
	if (equalsIgnoreCase(name, "TraditionalSM")) {
		mainMenu(0);
	} else if (equalsIgnoreCase(name, "BilinearPCF")) {
		shadowFilteringMenu(0);
	} else if (equalsIgnoreCase(name, "TricubicPCF")) {
		shadowFilteringMenu(1);
	} else if (equalsIgnoreCase(name, "VSM")) {
		shadowFilteringMenu(2);
	} else if (equalsIgnoreCase(name, "ESM")) {
		shadowFilteringMenu(3);
	} else if (equalsIgnoreCase(name, "EVSM")) {
		shadowFilteringMenu(4);
	} else if (equalsIgnoreCase(name, "MSM")) {
		shadowFilteringMenu(5);
	} else if (equalsIgnoreCase(name, "ConservativeSMSR")) {
		shadowRevectorizationBasedFilteringMenu(0);
	} else if (equalsIgnoreCase(name, "NonConservativeSMSR")) {
		shadowRevectorizationBasedFilteringMenu(1);
	} else if (equalsIgnoreCase(name, "RSMSS")) {
		shadowRevectorizationBasedFilteringMenu(2);
	} else if (equalsIgnoreCase(name, "RPCFPlusSMSR")) {
		shadowRevectorizationBasedFilteringMenu(3);
	} else if (equalsIgnoreCase(name, "RPCFPlusRSMSS")) {
		shadowRevectorizationBasedFilteringMenu(4);
	} else if (equalsIgnoreCase(name, "EDTSM")) {
		shadowRevectorizationBasedFilteringMenu(5);
	} else {
		fprintf(stderr, "ERROR: Unknown technique \"%s\". Valid techniques: "
		                "TraditionalSM, BilinearPCF, TricubicPCF, VSM, ESM, EVSM, MSM, "
		                "ConservativeSMSR, NonConservativeSMSR, RSMSS, RPCFPlusSMSR, "
		                "RPCFPlusRSMSS, EDTSM\n", name);
		return false;
	}
	return true;
}

int main(int argc, char **argv) {

	if (!parseAppArguments(argc, argv, appOptions)) {
		return 1;
	}

	if (appOptions.width > 0)
		windowWidth = appOptions.width;
	if (appOptions.height > 0)
		windowHeight = appOptions.height;

	glutInit(&argc, argv);
	glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH | GLUT_ALPHA);
	if (appOptions.offscreen) {
		glutInitWindowSize(1, 1);
	} else {
		glutInitWindowSize(windowWidth, windowHeight);
	}
	glutCreateWindow("Shadow Mapping");
	if (appOptions.offscreen) {
		glutHideWindow();
	}

	glutReshapeFunc(reshape);
	glutDisplayFunc(display);
	glutIdleFunc(idle);
	glutKeyboardFunc(keyboard);
	glutSpecialFunc(specialKeyboard);

	glewInit();
	if (appOptions.offscreen) {
		if (!createOffscreenTarget(windowWidth, windowHeight, offscreenTarget)) {
			return 1;
		}
		outputFBO = offscreenTarget.fbo;
	}
	initGL(appOptions.configFile);
	if (!selectTechnique(appOptions.technique)) {
		return 1;
	}

	initShader("Shaders/Common/Scene", SCENE_SHADER);
	initShader("Shaders/HardShadow/Shadow", SHADOW_MAPPING_SHADER);
	initShader("Shaders/HardShadow/ShadowMap/Moments", MOMENTS_SHADER);
	initShader("Shaders/HardShadow/ShadowMap/Exponential", EXPONENTIAL_SHADER);
	initShader("Shaders/HardShadow/ShadowMap/ExponentialMoments", EXPONENTIAL_MOMENT_SHADER);
	initShader("Shaders/HardShadow/Filter/GaussianFilter", GAUSSIAN_FILTER_SHADER);
	initShader("Shaders/HardShadow/Filter/LogGaussianFilter", LOG_GAUSSIAN_FILTER_SHADER);
	initShader("Shaders/HardShadow/Filter/MeanFilter", MEAN_FILTER_SHADER);
	initShader("Shaders/HardShadow/Filter/MorphologyFilter", MORPHOLOGY_FILTER_SHADER);
	initShader("Shaders/HardShadow/RBSM/ConservativeSMSR", CONSERVATIVE_RBSM_SHADER);
	initShader("Shaders/HardShadow/RBSM/NonConservativeSMSR", NON_CONSERVATIVE_RBSM_SHADER);
	initShader("Shaders/HardShadow/RBSM/FilteredRBSM", FILTERED_RBSM_SHADER);
	initShader("Shaders/Common/GBuffer", GBUFFER_SHADER);
	initShader("Shaders/Common/PhongShading", PHONG_SHADING_SHADER);
	glUseProgram(0); 

	if (appOptions.offscreen) {
		while (!offscreenDone) {
			display();
		}
		destroyOffscreenTarget(offscreenTarget);
	} else {
		glutMainLoop();
	}

	delete scene;
	delete sceneLoader;
	delete gaussianFilter;
	pba2DDeinitialization();
	cudaFree(GPUNormalizedEDTImage);
	return offscreenExitCode;

}
