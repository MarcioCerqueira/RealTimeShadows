#include <cstdint>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <GL/glew.h>
#include <GL/glut.h>
#include <opencv2/opencv.hpp>
#include <time.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#include "Apps/AppUtils.h"
#include "Viewers/MyGLTextureViewer.h"
#include "Viewers/MyGLGeometryViewer.h"
#include "Viewers/shader.h"
#include "Viewers/ShadowParams.h"
#include "IO/SceneLoader.h"
#include "Scene/Mesh.h"
#include "Scene/LightSource/LightSource.h"
#include "Scene/LightSource/UniformSampledLightSource.h"
#include "Scene/LightSource/QuadTreeLightSource.h"
#include "EDT/pba2D.h"
#include "Image.h"
#include "Filter.h"

#ifdef _WIN32
extern "C" {
	__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}
#endif

enum : std::uint8_t
{
	SHADOW_MAP_DEPTH = 0,
	SHADOW_MAP_COLOR = 1,
	TEMP_SHADOW_MAP_DEPTH = 2,
	TEMP_SHADOW_MAP_COLOR = 3,
	SAT_SHADOW_MAP_DEPTH = 4,
	SAT_SHADOW_MAP_COLOR = 5,
	HIERARCHICAL_SHADOW_MAP_DEPTH = 6,
	HIERARCHICAL_SHADOW_MAP_COLOR = 7,
	SOFT_SHADOW_MAP_DEPTH = 8,
	SOFT_SHADOW_MAP_COLOR = 9,
	HARD_SHADOW_MAP_DEPTH = 10,
	HARD_SHADOW_MAP_COLOR = 11,
	GBUFFER_MAP_DEPTH = 12,
	VERTEX_MAP_COLOR = 13,
	NORMAL_MAP_COLOR = 14,
	TEXTURE_MAP_COLOR = 15,
	PARTIAL_BLOCKER_SEARCH_MAP_DEPTH = 16,
	PARTIAL_BLOCKER_SEARCH_MAP_COLOR = 17,
	QUAD_TREE_REPROJECTION_DEPTH = 18,
	QUAD_TREE_REPROJECTION_COLOR = 19,
	TEMP_VISIBILITY_MAP_COLOR = 20,
	VISIBILITY_MAP_DEPTH = 21,
	VISIBILITY_MAP_COLOR = 22,
	CUDA_MAP_DEPTH = 23,
	CUDA_MAP_COLOR = 24,
	CUDA_POSITION_MAP_COLOR = 25
};

enum : std::uint8_t
{
	SCENE_SHADER = 0,
	CLEAR_IMAGE_SHADER = 1,
	COPY_IMAGE_SHADER = 2,
	PHONG_SHADING_SHADER = 3,
	GBUFFER_SHADER = 4,
	HARD_SHADOW_SHADER = 5,
	RSMSS_SHADER = 6,
	SMSR_SHADER = 7,
	DISCONTINUITY_SHADER = 8,
	MOMENT_SHADER = 9,
	EXPONENTIAL_SHADER = 10,
	SAT_HORIZONTAL_PASS_SHADER = 11,
	SAT_VERTICAL_PASS_SHADER = 12,
	PREPARE_MIN_MAX_SHADER = 13,
	MIN_MAX_SHADER = 14,
	PARTIAL_BLOCKER_SEARCH_SHADER = 15,
	PARTIAL_SHADOW_FILTERING_SHADER = 16,
	SCREEN_SPACE_PENUMBRA_SIZE_ESTIMATION_SHADER = 17,
	SCREEN_SPACE_SOFT_SHADOW_SHADER = 18,
	MEAN_FILTER_SHADER = 19,
	EDGE_FILTER_SHADER = 20,
	QUAD_TREE_REPROJECTION_SHADER = 21,
	QUAD_TREE_EVALUATION_SHADER = 22,
	REVECTORIZATION_BASED_QUAD_TREE_REPROJECTION_SHADER = 23,
	PLAUSIBLE_SOFT_SHADOW_SHADER = 24,
	RBSSM_SHADER = 25,
	ACCURATE_SOFT_SHADOW_SHADER = 26,
	REVECTORIZATION_BASED_ACCURATE_SOFT_SHADOW_SHADER = 27
};

enum : std::uint8_t
{
	SHADOW_FRAMEBUFFER = 0,
	TEMP_SHADOW_FRAMEBUFFER = 1,
	SAT_SHADOW_FRAMEBUFFER = 2,
	HIERARCHICAL_SHADOW_FRAMEBUFFER = 3,
	SOFT_SHADOW_FRAMEBUFFER = 4,
	HARD_SHADOW_FRAMEBUFFER = 5,
	GBUFFER_FRAMEBUFFER = 6,
	PARTIAL_BLOCKER_SEARCH_MAP_FRAMEBUFFER = 7,
	QUAD_TREE_REPROJECTION_FRAMEBUFFER = 8,
	VISIBILITY_FRAMEBUFFER = 9,
	CUDA_FRAMEBUFFER = 10
};

bool temp = false;
//Window size
int windowWidth = 1280;
int windowHeight = 720;

AppOptions appOptions;
OffscreenTarget offscreenTarget;
GLuint outputFBO = 0;
bool offscreenDone = false;
int offscreenExitCode = 0;
bool depthShadowMapArrayAllocated = false;
bool discontinuityMapArrayAllocated = false;

int shadowMapWidth = 512 * 2;
int shadowMapHeight = 512 * 2;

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
LightSource *lightSource;
UniformSampledLightSource *uniformSampledLightSource;
QuadTreeLightSource *quadTreeLightSource;
Filter *bilateralFilter;

GLuint textureArray[3];
GLuint textures[30];
GLuint frameBuffer[20];
GLuint sceneVBO[5];
GLuint sceneTextures[4];
GLuint queryObject[1];

glm::vec3 cameraEye;
glm::vec3 cameraAt;
glm::vec3 cameraUp;
glm::mat4 lightMVP;

GLuint ProgramObject = 0;
GLuint VertexShaderObject = 0;
GLuint FragmentShaderObject = 0;
GLuint shaderVS, shaderFS, shaderProg[30];   // handles to objects
GLint  linked;

float translationVector[3] = {0.0f, 0.0f, 0.0f};
float lightTranslationVector[3] = {0.0f, 0.0f, 0.0f};
float rotationAngles[3] = {0.0f, 0.0f, 0.0f};

bool translationOn = false;
bool lightTranslationOn = false;
bool rotationOn = false;
bool animationOn = false;
bool cameraOn = false;
bool shadowIntensityOn = false;
bool changeKernelSizeOn = false;
bool changeBlockerSearchSizeOn = false;
bool stop = false;

int vel = 1;
float animation = -1800;

bool quadTreeShadowMapIndices[17][17];
bool adaptiveSamplingFinalRendering = false;
bool firstFrame = true;
bool temporalCoherency = false;
int quadTreeHash[17][17];
int maxLevel = 4;
int quadTreeShadowMapSamples = 0;
int frameBufferIndices[4];

cudaGraphicsResource_t CUDAGraphicsResource[2];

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

void ensureAccurateSoftShadowResources(bool needDiscontinuityArray)
{
	if (!depthShadowMapArrayAllocated) {
		myGLTextureViewer.createDepthComponentTextureArray(textureArray, 0, shadowMapWidth, shadowMapHeight, 289);
		depthShadowMapArrayAllocated = true;
	}
	if (needDiscontinuityArray && !discontinuityMapArrayAllocated) {
		myGLTextureViewer.createRGBATextureArray(textureArray, 1, windowWidth, windowHeight, 289);
		discontinuityMapArrayAllocated = true;
	}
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
	myGLGeometryViewer.configurePhong(lightSource->getEye(), cameraEye);
	
	//glColor3f(0.0, 1.0, 0.0);
	myGLGeometryViewer.loadVBOs(sceneVBO, scene);
	myGLGeometryViewer.drawMesh(sceneVBO, scene->getIndicesSize(), scene->getTextureCoordsSize(), scene->getColorsSize(), scene->textureFromImage(), sceneTextures, 
		scene->getNumberOfTextures());

}

void updateLight()
{

	lightSource->setEye(glm::vec3(sceneLoader->getLightPosition()[0] + lightTranslationVector[0], sceneLoader->getLightPosition()[1] + lightTranslationVector[1], 
		sceneLoader->getLightPosition()[2] + lightTranslationVector[2]));
	uniformSampledLightSource->setEye(glm::vec3(sceneLoader->getLightPosition()[0] + lightTranslationVector[0], sceneLoader->getLightPosition()[1] + lightTranslationVector[1], 
		sceneLoader->getLightPosition()[2] + lightTranslationVector[2]));
	quadTreeLightSource->setEye(glm::vec3(sceneLoader->getLightPosition()[0] + lightTranslationVector[0], sceneLoader->getLightPosition()[1] + lightTranslationVector[1], 
		sceneLoader->getLightPosition()[2] + lightTranslationVector[2]));

	if(animationOn) {
		lightSource->setEye(glm::mat3(glm::rotate((float)animation/10, glm::vec3(0, 1, 0))) * lightSource->getEye());
		uniformSampledLightSource->setEye(glm::mat3(glm::rotate((float)animation/10, glm::vec3(0, 1, 0))) * ((LightSource*)uniformSampledLightSource)->getEye());
		quadTreeLightSource->setEye(glm::mat3(glm::rotate((float)animation/10, glm::vec3(0, 1, 0))) * ((LightSource*)quadTreeLightSource)->getEye());
	}

}

void displaySceneFromLightPOV()
{

	glViewport(0, 0, shadowMapWidth, shadowMapHeight);
	
	if(!shadowParams.monteCarlo && !shadowParams.adaptiveSampling) updateLight();

	if(shadowParams.SAVSM || shadowParams.VSSM || shadowParams.MSSM) {
		glUseProgram(shaderProg[MOMENT_SHADER]);
		myGLGeometryViewer.setShaderProg(shaderProg[MOMENT_SHADER]);
		myGLGeometryViewer.configureMoments(shadowParams);
		myGLGeometryViewer.configureLinearization();
	} else if(shadowParams.ESSM) {
		glUseProgram(shaderProg[EXPONENTIAL_SHADER]);
		myGLGeometryViewer.setShaderProg(shaderProg[EXPONENTIAL_SHADER]);
		myGLGeometryViewer.configureLinearization();
	} else {
		glUseProgram(shaderProg[SCENE_SHADER]);
		myGLGeometryViewer.setShaderProg(shaderProg[SCENE_SHADER]);
	}
	
	glPolygonOffset(4.0f, 20.0f);
	glEnable(GL_POLYGON_OFFSET_FILL);

	myGLGeometryViewer.setEye(lightSource->getEye());
	myGLGeometryViewer.setLook(lightSource->getAt());
	myGLGeometryViewer.setUp(lightSource->getUp());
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
	
	displayScene();
	glUseProgram(0);

}

void displaySceneFromCameraPOV(GLuint shader)
{

	glViewport(0, 0, windowWidth, windowHeight);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	
	updateLight();
	lightSource->setEye(glm::mat3(glm::rotate((float)180.0, glm::vec3(0, 1, 0))) * lightSource->getEye());
	
	glUseProgram(shader);
	myGLGeometryViewer.setShaderProg(shader);
	shadowParams.shadowMap = textures[SHADOW_MAP_DEPTH];
	if(shadowParams.SAVSM || shadowParams.VSSM || shadowParams.ESSM || shadowParams.MSSM)  {
		if(shadowParams.SAT)
			shadowParams.SATShadowMap = textures[SAT_SHADOW_MAP_COLOR];
		else
			shadowParams.SATShadowMap = textures[SHADOW_MAP_COLOR];
	} else {
		shadowParams.softShadowMap = textures[SOFT_SHADOW_MAP_COLOR];
	}
	if(shadowParams.useHierarchicalShadowMap) 
		shadowParams.hierarchicalShadowMap = textures[HIERARCHICAL_SHADOW_MAP_COLOR];

	shadowParams.lightMVP = lightMVP;
	shadowParams.renderFromCamera = true;
	shadowParams.renderFromGBuffer = shadowParams.softShadowMap;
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
	
	if(!shadowParams.adaptiveSampling || (shadowParams.adaptiveSampling && adaptiveSamplingFinalRendering)) {
		updateLight();
		lightSource->setEye(glm::mat3(glm::rotate((float)180.0, glm::vec3(0, 1, 0))) * lightSource->getEye());
	}

	glUseProgram(shader);
	myGLGeometryViewer.setShaderProg(shader);
	myGLTextureViewer.setShaderProg(shader);

	shadowParams.shadowMap = textures[SHADOW_MAP_DEPTH];
	shadowParams.softShadowMap = textures[SOFT_SHADOW_MAP_COLOR];
	shadowParams.vertexMap = textures[VERTEX_MAP_COLOR];
	shadowParams.normalMap = textures[NORMAL_MAP_COLOR];
	shadowParams.colorMap = textures[TEXTURE_MAP_COLOR];
	shadowParams.lightMVP = lightMVP;
	if(shadowParams.useHardShadowMap)
		shadowParams.hardShadowMap = textures[HARD_SHADOW_MAP_COLOR];
	if(shadowParams.usePartialAverageBlockerDepthMap)
		shadowParams.hardShadowMap = textures[PARTIAL_BLOCKER_SEARCH_MAP_COLOR];
	if(shadowParams.useHierarchicalShadowMap) 
		shadowParams.hierarchicalShadowMap = textures[HIERARCHICAL_SHADOW_MAP_COLOR];
	if(shadowParams.SAVSM || shadowParams.VSSM || shadowParams.ESSM || shadowParams.MSSM)  {
		if(shadowParams.SAT) shadowParams.SATShadowMap = textures[SAT_SHADOW_MAP_COLOR];
		else shadowParams.SATShadowMap = textures[SHADOW_MAP_COLOR];
	}
	if(shadowParams.SSPCSS || shadowParams.SSABSS || shadowParams.SSSM || shadowParams.SSRBSSM) 
		myGLTextureViewer.configureSeparableFilter(bilateralFilter->getOrder(), bilateralFilter->getKernel(), false, false, bilateralFilter->getSigmaSpace(), 
			bilateralFilter->getSigmaColor());
	if(shadowParams.monteCarlo || shadowParams.adaptiveSampling)
		shadowParams.shadowMapArray = textureArray[0];
	if(shadowParams.revectorizationBasedAdaptiveSampling) {
		shadowParams.discontinuityMapArray = textureArray[1];
		shadowParams.visibilityMap = textures[VISIBILITY_MAP_COLOR];
	}
	
	shadowParams.renderFromCamera = false;
	shadowParams.renderFromGBuffer = true;

	myGLGeometryViewer.setEye(cameraEye);
	myGLGeometryViewer.setLook(cameraAt);
	myGLGeometryViewer.setUp(cameraUp);
	myGLGeometryViewer.configureAmbient(windowWidth, windowHeight);
	myGLGeometryViewer.configureShadow(shadowParams);
	myGLGeometryViewer.setIsCameraViewpoint(true);
	
	glm::mat4 model = myGLGeometryViewer.getModelMatrix();
	
	model *= glm::translate(glm::vec3(translationVector[0], translationVector[1], translationVector[2]));
	model *= glm::rotate(rotationAngles[0], glm::vec3(1, 0, 0));
	model *= glm::rotate(rotationAngles[1], glm::vec3(0, 1, 0));
	model *= glm::rotate(rotationAngles[2], glm::vec3(0, 0, 1));

	myGLGeometryViewer.setModelMatrix(model);
	myGLGeometryViewer.configurePhong(lightSource->getEye(), cameraEye);

	myGLTextureViewer.drawTextureQuad();
	
	glUseProgram(0);

}

void computeChildIndices(int level, int nodeIndex, int *childIndex)
{

	int div = powf(2, level);
	int	x = nodeIndex % div;
	int	y = nodeIndex / div;
	int baseIndex = 2 * x + powf(2, level + 2) * y;
	childIndex[0] = baseIndex;
	childIndex[1] = baseIndex + 1;
	childIndex[2] = baseIndex + powf(2, level + 1);
	childIndex[3] = baseIndex + powf(2, level + 1) + 1;

}

bool evaluateSubAreaLightSource(QuadTreeLightSource *quadTree, int nodeIndex)
{

	int level = quadTree->getLevel();
	int childFactor = 16/powf(2, level);
	int parentFactor = powf(2, level);

	for(int index = 0; index < 4; index++) {

		int x = (index % 2) * childFactor + (nodeIndex % parentFactor) * childFactor;
		int y = (index / 2) * childFactor + (nodeIndex / parentFactor) * childFactor;
	
		if(quadTreeShadowMapIndices[x][y]) {
			shadowParams.localQuadTreeHash[index] = quadTreeHash[x][y];
			continue;
		} else {
			quadTreeShadowMapIndices[x][y] = true;
		}

		lightSource->setEye(quadTree->getEye(index));
		lightSource->setAt(quadTree->getAt(index));
		
		quadTreeHash[x][y] = quadTreeShadowMapSamples;
		shadowParams.localQuadTreeHash[index] = quadTreeShadowMapSamples;
		
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
		glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, textureArray[0], 0, quadTreeShadowMapSamples);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
		glClearColor(1.0f, 1.0f, 1.0f, 1.0);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		displaySceneFromLightPOV();
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
		if(shadowParams.revectorizationBasedAdaptiveSampling) {
			
			glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[HARD_SHADOW_MAP_DEPTH], 0);
			glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, textureArray[1], 0, quadTreeShadowMapSamples);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			
			shadowParams.currentShadowMapSample = quadTreeShadowMapSamples;
			shadowParams.revectorizationBasedQuadTreeEvaluation = false;
			bool prevQuadTreeEvaluation = shadowParams.quadTreeEvaluation;
			shadowParams.quadTreeEvaluation = false;
			
			glClearColor(1.0f, 1.0f, 1.0f, 1.0);
			glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
			displaySceneFromGBuffer(shaderProg[DISCONTINUITY_SHADER]);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			shadowParams.quadTreeEvaluation = prevQuadTreeEvaluation;
			
		}
		
		shadowParams.lightMVPs[quadTreeShadowMapSamples] = lightMVP;
		quadTreeShadowMapSamples++;

	}
	glFinish();
	
	lightSource->setEye(((LightSource*)quadTree)->getEye());
	lightSource->setAt(((LightSource*)quadTree)->getAt());

	glDisable(GL_CULL_FACE);
	glDisable(GL_POLYGON_OFFSET_FILL);
	
	if(shadowParams.revectorizationBasedAdaptiveSampling) {
		shadowParams.revectorizationBasedQuadTreeEvaluation = true;
		shadowParams.quadTreeLevel = level;
	}

	glClearColor(0.63f, 0.82f, 0.96f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[QUAD_TREE_REPROJECTION_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	if(shadowParams.revectorizationBasedQuadTreeEvaluation) displaySceneFromGBuffer(shaderProg[REVECTORIZATION_BASED_QUAD_TREE_REPROJECTION_SHADER]);
	else displaySceneFromGBuffer(shaderProg[QUAD_TREE_REPROJECTION_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glFinish();
	
	if(shadowParams.revectorizationBasedAdaptiveSampling) {

		myGLTextureViewer.setShaderProg(shaderProg[COPY_IMAGE_SHADER]);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[VISIBILITY_FRAMEBUFFER]);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		glViewport(0, 0, windowWidth, windowHeight);
		myGLTextureViewer.drawTextureOnShader(textures[TEMP_VISIBILITY_MAP_COLOR], windowWidth, windowHeight);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glFinish();
	
	}

	if(shadowParams.revectorizationBasedAdaptiveSampling) shadowParams.revectorizationBasedQuadTreeEvaluation = false;
	
	int div = 1;
	
	if(shadowParams.revectorizationBasedAdaptiveSampling) {
		
		if(shadowParams.RPCF) {
			
			if(level == 0 || level == 1) div = 1;
			else if(level == 2 || level == 3) div = 3;
			else div = 6;
			
		} else {

			if(level == 0 || level == 1) div = 1;
			else if(level == 2 || level == 3) div = 2;
			else div = 4;
		
		}

	} else if(shadowParams.adaptiveSamplingLowerAccuracy) {
		
		div = 4;
	
	}

	glBindFramebuffer(GL_FRAMEBUFFER, outputFBO);
	glBeginQuery(GL_SAMPLES_PASSED, queryObject[0]);
	myGLTextureViewer.setShaderProg(shaderProg[QUAD_TREE_EVALUATION_SHADER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glViewport(0, 0, windowWidth/div, windowHeight/div);
	myGLTextureViewer.drawTextureOnShader(textures[QUAD_TREE_REPROJECTION_COLOR], windowWidth/div, windowHeight/div);
	glEndQuery(GL_SAMPLES_PASSED);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	GLuint output;
	glGetQueryObjectuiv(queryObject[0], GL_QUERY_RESULT, &output);

	glFinish();
	return (bool)output;

}

void evaluateAreaLightSource(QuadTreeLightSource *quadTree, int nodeIndex) 
{
	
	if(quadTree->getLevel() == maxLevel) return;

	QuadTreeLightSource *tempNode = NULL;
	int childIndex[4] = {0};
	int level = quadTree->getLevel();
	computeChildIndices(level, nodeIndex, childIndex);
		
	if(shadowParams.revectorizationBasedAdaptiveSampling && temporalCoherency) {

		//for visibility map
		if(quadTree->getLevel() == 0) 
			evaluateSubAreaLightSource(quadTree, nodeIndex);
	
		if(quadTree->hasAnyChildren()) {
			
			//condensation
			if(!quadTree->getChildNode(0)->hasAnyChildren() && !quadTree->getChildNode(1)->hasAnyChildren() && 
				!quadTree->getChildNode(2)->hasAnyChildren() && !quadTree->getChildNode(3)->hasAnyChildren()) {
				
				bool isSubdivisionRequired = evaluateSubAreaLightSource(quadTree, nodeIndex);
				if(!isSubdivisionRequired) {
					
					quadTree->condense();
					return;
		
				}

			} 
			
			for(int childNode = 0; childNode < 4; childNode++) {
				
				tempNode = quadTree->getChildNode(childNode);
				evaluateAreaLightSource(tempNode, childIndex[childNode]);
			
			}

			return;
		
		}

	}

	//refinement
	bool isSubdivisionRequired = evaluateSubAreaLightSource(quadTree, nodeIndex);
	if(isSubdivisionRequired) {

		quadTree->subdivide();
		for(int childNode = 0; childNode < 4; childNode++) {
			tempNode = quadTree->getChildNode(childNode);
			evaluateAreaLightSource(tempNode, childIndex[childNode]);
		}

	}
	
}

void renderSubAreaLightSource(QuadTreeLightSource *quadTree, int nodeIndex) 
{

	int level = quadTree->getLevel();
	int childFactor = 16/powf(2, level);
	int parentFactor = powf(2, level);
	
	for(int sample = 0; sample < 4; sample++) {

		int x = (sample % 2) * childFactor + (nodeIndex % parentFactor) * childFactor;
		int y = (sample / 2) * childFactor + (nodeIndex / parentFactor) * childFactor;
		
		if(quadTreeShadowMapIndices[x][y]) {
			int index = quadTreeHash[x][y];
			if(index >= 0 && index < 1024) {
				shadowParams.accFactor[index] = (float)level;
			}
			continue;
		} else {
			quadTreeShadowMapIndices[x][y] = true;
		}

		lightSource->setEye(quadTree->getEye(sample));
		lightSource->setAt(quadTree->getAt(sample));
		
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
		glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, textureArray[0], 0, quadTreeShadowMapSamples);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);

		glClearColor(1.0f, 1.0f, 1.0f, 1.0);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		displaySceneFromLightPOV();
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
		quadTreeHash[x][y] = quadTreeShadowMapSamples;
		shadowParams.lightMVPs[quadTreeShadowMapSamples] = lightMVP;
		shadowParams.accFactor[quadTreeShadowMapSamples] = (float)level;
		quadTreeShadowMapSamples++;

	}

}

void renderAreaLightSource(QuadTreeLightSource *quadTree, int nodeIndex) 
{

	if(quadTree->hasAnyChildren()) {

		QuadTreeLightSource *tempNode = NULL;
		int childIndex[4] = {0};
		int level = quadTree->getLevel();
		computeChildIndices(level, nodeIndex, childIndex);
	
		for(int childNode = 0; childNode < 4; childNode++) {
			tempNode = quadTree->getChildNode(childNode);
			renderAreaLightSource(tempNode, childIndex[childNode]);
		}

	} else {

		renderSubAreaLightSource(quadTree, nodeIndex);

	}
	
}

void renderHSM()
{

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HIERARCHICAL_SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[HIERARCHICAL_SHADOW_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[HIERARCHICAL_SHADOW_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
	myGLTextureViewer.setShaderProg(shaderProg[PREPARE_MIN_MAX_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HIERARCHICAL_SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glViewport(0, 0, shadowMapWidth, shadowMapHeight);
	glUseProgram(shaderProg[PREPARE_MIN_MAX_SHADER]);
	glUniform1f(glGetUniformLocation(shaderProg[PREPARE_MIN_MAX_SHADER], "HSMAlpha"), shadowParams.HSMAlpha);
	glUniform1f(glGetUniformLocation(shaderProg[PREPARE_MIN_MAX_SHADER], "HSMBeta"), shadowParams.HSMBeta);
	myGLTextureViewer.drawTextureOnShader(textures[SHADOW_MAP_DEPTH], shadowMapWidth, shadowMapHeight);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	int m = std::logf(shadowMapWidth)/std::logf(2);
	int factor;

	for(int iteration = 1; iteration < m; iteration++) {
		
		factor = powf(2.0, iteration);
		
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_DEPTH], 0);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], iteration);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
		myGLTextureViewer.setShaderProg(shaderProg[MIN_MAX_SHADER]);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		glViewport(0, 0, shadowMapWidth/factor, shadowMapHeight/factor);
		glUseProgram(shaderProg[MIN_MAX_SHADER]);
		glUniform1i(glGetUniformLocation(shaderProg[MIN_MAX_SHADER], "iteration"), iteration);
		myGLTextureViewer.drawTextureOnShader(textures[HIERARCHICAL_SHADOW_MAP_COLOR], shadowMapWidth/factor, shadowMapHeight/factor);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);

		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HIERARCHICAL_SHADOW_FRAMEBUFFER]);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[HIERARCHICAL_SHADOW_MAP_DEPTH], 0);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[HIERARCHICAL_SHADOW_MAP_COLOR], iteration);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
		myGLTextureViewer.setShaderProg(shaderProg[COPY_IMAGE_SHADER]);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HIERARCHICAL_SHADOW_FRAMEBUFFER]);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		glViewport(0, 0, shadowMapWidth/factor, shadowMapHeight/factor);
		myGLTextureViewer.drawTextureOnShader(textures[TEMP_SHADOW_MAP_COLOR], shadowMapWidth/factor, shadowMapHeight/factor);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);

	}
		
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

}

void renderMonteCarlo()
{
	ensureAccurateSoftShadowResources(false);

	myGLTextureViewer.setShaderProg(shaderProg[CLEAR_IMAGE_SHADER]);
	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glViewport(0, 0, windowWidth, windowHeight);
	myGLTextureViewer.drawTextureOnShader(textures[SHADOW_MAP_COLOR], windowWidth, windowHeight);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	updateLight();

	lightSource->setEye(((LightSource*)uniformSampledLightSource)->getEye());
	lightSource->setAt(((LightSource*)uniformSampledLightSource)->getAt());

	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	displaySceneFromCameraPOV(shaderProg[GBUFFER_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	int pointLightSample = 0;
	
	while(pointLightSample < uniformSampledLightSource->getNumberOfPointLights()) {

		lightSource->setEye(uniformSampledLightSource->getEye(pointLightSample));
		lightSource->setAt(uniformSampledLightSource->getAt(pointLightSample));
	
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
		glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, textureArray[0], 0, pointLightSample);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);

		glClearColor(1.0f, 1.0f, 1.0f, 1.0);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		displaySceneFromLightPOV();
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
		shadowParams.lightMVPs[pointLightSample] = lightMVP;
		pointLightSample++;

	}

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	lightSource->setEye(((LightSource*)uniformSampledLightSource)->getEye());
	lightSource->setAt(((LightSource*)uniformSampledLightSource)->getAt());

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	displaySceneFromGBuffer(shaderProg[ACCURATE_SOFT_SHADOW_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	glFinish();
	
}

void renderAdaptiveLightSourceSampling()
{
	ensureAccurateSoftShadowResources(shadowParams.revectorizationBasedAdaptiveSampling);

	myGLTextureViewer.setShaderProg(shaderProg[CLEAR_IMAGE_SHADER]);
	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glViewport(0, 0, windowWidth, windowHeight);
	myGLTextureViewer.drawTextureOnShader(textures[SHADOW_MAP_COLOR], windowWidth, windowHeight);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	updateLight();
	if(!(shadowParams.revectorizationBasedAdaptiveSampling && temporalCoherency && !firstFrame)) {
		quadTreeLightSource->buildFirstLevel();
		firstFrame = false;
	} else {
		quadTreeLightSource->updateReferenceSamples(((LightSource*)quadTreeLightSource)->getEye(), ((LightSource*)quadTreeLightSource)->getAt());
	}

	lightSource->setEye(((LightSource*)quadTreeLightSource)->getEye());
	lightSource->setAt(((LightSource*)quadTreeLightSource)->getAt());
	
	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	displaySceneFromCameraPOV(shaderProg[GBUFFER_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	for(int x = 0; x < 17; x++) for(int y = 0; y < 17; y++) { quadTreeShadowMapIndices[x][y] = false; quadTreeHash[x][y] = -1; }
	
	quadTreeShadowMapSamples = 0;
	shadowParams.quadTreeEvaluation = true;
	evaluateAreaLightSource(quadTreeLightSource, quadTreeLightSource->getLevel());
	shadowParams.quadTreeEvaluation = false;
	
	renderAreaLightSource(quadTreeLightSource, quadTreeLightSource->getLevel());
	
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[HARD_SHADOW_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[HARD_SHADOW_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
	lightSource->setEye(((LightSource*)quadTreeLightSource)->getEye());
	lightSource->setAt(((LightSource*)quadTreeLightSource)->getAt());

	shadowParams.numberOfSamples = quadTreeShadowMapSamples;
	adaptiveSamplingFinalRendering = true;
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	if(shadowParams.revectorizationBasedAdaptiveSampling) {
		shadowParams.revectorizationBasedQuadTreeEvaluation = true;
		displaySceneFromGBuffer(shaderProg[REVECTORIZATION_BASED_ACCURATE_SOFT_SHADOW_SHADER]);
		shadowParams.revectorizationBasedQuadTreeEvaluation = false;
	} else {
		displaySceneFromGBuffer(shaderProg[ACCURATE_SOFT_SHADOW_SHADER]);
	}
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	adaptiveSamplingFinalRendering = false;

	glFinish();
	
	if(shadowParams.revectorizationBasedAdaptiveSampling) {
		if(shadowParams.RPCF && quadTreeShadowMapSamples <= 9) //level <= 1
			shadowParams.RPCF = false;
		else if(!shadowParams.RPCF && quadTreeShadowMapSamples >= 81) //level >= 3
			shadowParams.RPCF = true;
	}
	
	if(!(shadowParams.revectorizationBasedAdaptiveSampling && temporalCoherency)) {
		delete quadTreeLightSource;
		quadTreeLightSource = new QuadTreeLightSource(lightSource);
	}
	
}

void computeEDT() 
{

	pbaCudaBindTexture(CUDAGraphicsResource);
	pba2DSoftShadowVoronoiDiagram(16, 16, 16, shadowParams.shadowIntensity);
	pbaCudaUnbindTexture(CUDAGraphicsResource);
	
	myGLTextureViewer.setShaderProg(shaderProg[MEAN_FILTER_SHADER]);
	myGLGeometryViewer.setShaderProg(shaderProg[MEAN_FILTER_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glViewport(0, 0, windowWidth, windowHeight);
	myGLTextureViewer.configureSeparableFilter(shadowParams.kernelSize, true, false, shadowParams.shadowIntensity);
	myGLGeometryViewer.configurePhong(lightSource->getEye(), cameraEye);
	myGLGeometryViewer.configureGBuffer(shadowParams);
	myGLGeometryViewer.configureLinearization();
	myGLTextureViewer.drawTextureOnShader(textures[CUDA_MAP_COLOR], windowWidth, windowHeight);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glViewport(0, 0, windowWidth, windowHeight);
	myGLTextureViewer.configureSeparableFilter(shadowParams.kernelSize, false, true, shadowParams.shadowIntensity);
	myGLGeometryViewer.configurePhong(lightSource->getEye(), cameraEye);
	myGLGeometryViewer.configureGBuffer(shadowParams);
	myGLGeometryViewer.configureLinearization();
	myGLTextureViewer.drawTextureOnShader(textures[HARD_SHADOW_MAP_COLOR], windowWidth, windowHeight);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

}

void renderSoftShadows() 
{

	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	displaySceneFromCameraPOV(shaderProg[GBUFFER_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	glClearColor(0.0f, 0.0f, 0.0f, 0.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	displaySceneFromLightPOV();
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	glBindTexture(GL_TEXTURE_2D, textures[SHADOW_MAP_COLOR]);
	glGenerateMipmap(GL_TEXTURE_2D);

	if(shadowParams.SAT) {
	
		int m = std::logf(shadowMapWidth)/std::logf(2);
		for(int iteration = 0; iteration < m; iteration++) {

			glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
			glViewport(0, 0, shadowMapWidth, shadowMapHeight);
			myGLTextureViewer.setShaderProg(shaderProg[SAT_HORIZONTAL_PASS_SHADER]);
			glUseProgram(shaderProg[SAT_HORIZONTAL_PASS_SHADER]);
			glUniform1i(glGetUniformLocation(shaderProg[SAT_HORIZONTAL_PASS_SHADER], "iteration"), iteration);
			if(iteration == 0)
				myGLTextureViewer.drawTextureOnShader(textures[SHADOW_MAP_COLOR], shadowMapWidth, shadowMapHeight);
			else
				myGLTextureViewer.drawTextureOnShader(textures[SAT_SHADOW_MAP_COLOR], shadowMapWidth, shadowMapHeight);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);

			glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SAT_SHADOW_FRAMEBUFFER]);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
			glViewport(0, 0, shadowMapWidth, shadowMapHeight);
			myGLTextureViewer.setShaderProg(shaderProg[SAT_VERTICAL_PASS_SHADER]);
			glUseProgram(shaderProg[SAT_VERTICAL_PASS_SHADER]);
			glUniform1i(glGetUniformLocation(shaderProg[SAT_VERTICAL_PASS_SHADER], "iteration"), iteration);
			myGLTextureViewer.drawTextureOnShader(textures[TEMP_SHADOW_MAP_COLOR], shadowMapWidth, shadowMapHeight);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			
		}
		
	}

	if(shadowParams.useHierarchicalShadowMap) renderHSM();
	
	glDisable(GL_CULL_FACE);
	glDisable(GL_POLYGON_OFFSET_FILL);
	
	if(shadowParams.EDTSSM) {
	
		/*
		glClearColor(0.0f, 0.0f, 0.0f, 1.0);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[CUDA_FRAMEBUFFER]);
		displaySceneFromGBuffer(shaderProg[SMSR_SHADER]);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		*/

		glClearColor(0.0f, 0.0f, 0.0f, 1.0);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
		displaySceneFromGBuffer(shaderProg[SMSR_SHADER]);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		
		myGLTextureViewer.setShaderProg(shaderProg[EDGE_FILTER_SHADER]);
		myGLGeometryViewer.setShaderProg(shaderProg[EDGE_FILTER_SHADER]);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[CUDA_FRAMEBUFFER]);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		glViewport(0, 0, windowWidth, windowHeight);
		myGLTextureViewer.configureSeparableFilter(1, false, false, shadowParams.shadowIntensity);
		myGLGeometryViewer.configurePhong(lightSource->getEye(), cameraEye);
		myGLGeometryViewer.configureGBuffer(shadowParams);
		myGLGeometryViewer.configureShadow(shadowParams);
		myGLGeometryViewer.configureLinearization();
		myGLTextureViewer.drawTextureOnShader(textures[SOFT_SHADOW_MAP_COLOR], windowWidth, windowHeight);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);

		computeEDT();

	} else {
	
		glClearColor(0.0f, 0.0f, 0.0f, 1.0);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
		glBeginQuery(GL_SAMPLES_PASSED, queryObject[0]);
		if(shadowParams.RBSSM) displaySceneFromGBuffer(shaderProg[RBSSM_SHADER]);
		else displaySceneFromGBuffer(shaderProg[PLAUSIBLE_SOFT_SHADOW_SHADER]);
		glEndQuery(GL_SAMPLES_PASSED);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		GLuint output;
		glGetQueryObjectuiv(queryObject[0], GL_QUERY_RESULT, &output);
		//std::cout << output << std::endl;

	}
	
}

void renderScreenSpaceSoftShadows()
{
	
	glBindFramebuffer(GL_FRAMEBUFFER, outputFBO);
	myGLTextureViewer.setShaderProg(shaderProg[CLEAR_IMAGE_SHADER]);
	myGLTextureViewer.drawTextureOnShader(textures[SHADOW_MAP_COLOR], shadowMapWidth, shadowMapHeight);
	
	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	displaySceneFromCameraPOV(shaderProg[GBUFFER_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	displaySceneFromLightPOV();
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	if(shadowParams.useHierarchicalShadowMap) renderHSM();
	
	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	if(shadowParams.SSRBSSM) displaySceneFromGBuffer(shaderProg[RSMSS_SHADER]);
	else if(shadowParams.SSEDTSSM) displaySceneFromGBuffer(shaderProg[SMSR_SHADER]);
	else displaySceneFromGBuffer(shaderProg[HARD_SHADOW_SHADER]);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	if(shadowParams.SSEDTSSM) {

		shadowParams.useHardShadowMap = true;
		glClearColor(0.0f, 0.0f, 0.0f, 1.0);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[CUDA_FRAMEBUFFER]);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		displaySceneFromGBuffer(shaderProg[SCREEN_SPACE_PENUMBRA_SIZE_ESTIMATION_SHADER]);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		shadowParams.useHardShadowMap = false;

		computeEDT();

	} else {

		if(shadowParams.SSPCSS || shadowParams.SSSM) {
		
			shadowParams.useHardShadowMap = true;
			glClearColor(0.0f, 0.0f, 0.0f, 1.0);
			glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[PARTIAL_BLOCKER_SEARCH_MAP_FRAMEBUFFER]);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
			displaySceneFromGBuffer(shaderProg[PARTIAL_BLOCKER_SEARCH_SHADER]);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			shadowParams.useHardShadowMap = false;
	
		}

		glClearColor(0.0f, 0.0f, 0.0f, 1.0);
		if(shadowParams.SSPCSS || shadowParams.SSSM) {
			shadowParams.usePartialAverageBlockerDepthMap = true;
			glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
		} else {
			shadowParams.useHardShadowMap = true;
			glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[PARTIAL_BLOCKER_SEARCH_MAP_FRAMEBUFFER]);
		}
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		displaySceneFromGBuffer(shaderProg[PARTIAL_SHADOW_FILTERING_SHADER]);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		if(shadowParams.SSPCSS || shadowParams.SSSM) shadowParams.usePartialAverageBlockerDepthMap = false;
		else shadowParams.useHardShadowMap = false;
	
		if(shadowParams.SSPCSS || shadowParams.SSSM) shadowParams.useHardShadowMap = true;
		else shadowParams.usePartialAverageBlockerDepthMap = true;	
		glClearColor(0.0f, 0.0f, 0.0f, 1.0);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		displaySceneFromGBuffer(shaderProg[SCREEN_SPACE_SOFT_SHADOW_SHADER]);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		if(shadowParams.SSPCSS || shadowParams.SSSM) shadowParams.useHardShadowMap = false;
		else shadowParams.usePartialAverageBlockerDepthMap = false;

	}

	glDisable(GL_CULL_FACE);
	glDisable(GL_POLYGON_OFFSET_FILL);
	
}

void deferredShading()
{
	
	shadowParams.useSoftShadowMap = true;
	glBindFramebuffer(GL_FRAMEBUFFER, outputFBO);
	glClearColor(0.63f, 0.82f, 0.96f, 1.0);
	displaySceneFromGBuffer(shaderProg[PHONG_SHADING_SHADER]);
	shadowParams.useSoftShadowMap = false;

}

void display()
{
	beginFrameTiming(appOptions);

	if(shadowParams.monteCarlo)
		renderMonteCarlo();
	else if(shadowParams.adaptiveSampling)
		renderAdaptiveLightSourceSampling();
	else if(shadowParams.SSPCSS || shadowParams.SSABSS || shadowParams.SSSM || shadowParams.SSRBSSM || shadowParams.SSEDTSSM)
		renderScreenSpaceSoftShadows();
	else 
		renderSoftShadows();

	deferredShading();
	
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

void keyboard(unsigned char key, int x, int y) 
{

	switch(key) {
	case 27:
		exit(0);
		break;
	case 's':
		shadowParams.SAT = !shadowParams.SAT;
		break;
	case 'k':
		std::cout << shadowParams.kernelSize << '\n';
		break;
	case 'b':
		std::cout << shadowParams.blockerSearchSize << '\n';
		break;
	case 'q':
		std::cout << quadTreeShadowMapSamples << '\n';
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
			shadowParams.kernelSize += 2;
		if(changeBlockerSearchSizeOn)
			shadowParams.blockerSearchSize += 2;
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
		if(changeKernelSizeOn)
			shadowParams.kernelSize -= 2;
		if(changeBlockerSearchSizeOn)
			shadowParams.blockerSearchSize -= 2;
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

void resetShadowParameters() {
	
	shadowParams.monteCarlo = false;
	shadowParams.adaptiveSampling = false;
	shadowParams.revectorizationBasedAdaptiveSampling = false;
	shadowParams.adaptiveSamplingLowerAccuracy = false;
	shadowParams.quadTreeEvaluation = false;
	shadowParams.PCSS = false;
	shadowParams.SAVSM = false;
	shadowParams.VSSM = false;
	shadowParams.ESSM = false;
	shadowParams.MSSM = false;
	shadowParams.RBSSM = false;
	shadowParams.EDTSSM = false;
	shadowParams.SSPCSS = false;
	shadowParams.SSABSS = false;
	shadowParams.SSSM = false;
	shadowParams.SSRBSSM = false;
	shadowParams.SSEDTSSM = false;
	shadowParams.useHardShadowMap = false;
	shadowParams.useSoftShadowMap = false;
	shadowParams.usePartialAverageBlockerDepthMap = false;
	shadowParams.useHierarchicalShadowMap = false;
	shadowParams.kernelSize = 7;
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
				
			if(animationOn)
				stop = true;
			else
				animationOn = !animationOn;
			/*
			animationOn = !animationOn;
			animation = 0;
			*/
			break;
		case 1:
			shadowIntensityOn = !shadowIntensityOn;
			break;
		case 2:
			printf("LightPosition: %f %f %f\n", lightSource->getEye()[0], lightSource->getEye()[1], lightSource->getEye()[2]);
			printf("LightAt: %f %f %f\n", lightSource->getAt()[0], lightSource->getAt()[1], lightSource->getAt()[2]);
			printf("CameraPosition: %f %f %f\n", cameraEye[0], cameraEye[1], cameraEye[2]);
			printf("CameraAt: %f %f %f\n", cameraAt[0], cameraAt[1], cameraAt[2]);
			printf("Global Translation: %f %f %f\n", translationVector[0], translationVector[1], translationVector[2]);
			printf("Global Rotation: %f %f %f\n", rotationAngles[0], rotationAngles[1], rotationAngles[2]);
			break;
		default:
			break;
	}

}

void accurateSoftShadowMenu(int id) {
	
	switch(id) {
	case 0:
		resetShadowParameters();
		shadowParams.monteCarlo = true;
		shadowParams.numberOfSamples = uniformSampledLightSource->getNumberOfPointLights();
		for(int s = 0; s < shadowParams.numberOfSamples; s++) shadowParams.accFactor[s] = 1.0;
		break;
	case 1:
		resetShadowParameters();
		shadowParams.adaptiveSampling = true;
		break;
	case 2:
		resetShadowParameters();
		shadowParams.adaptiveSampling = true;
		shadowParams.revectorizationBasedAdaptiveSampling = true;
		shadowParams.adaptiveSamplingLowerAccuracy = true;
		shadowParams.RPCF = false;
		break;
	case 3:
		shadowParams.adaptiveSamplingLowerAccuracy = true;
		break;
	default:
		break;
	}

}
	
void plausibleSoftShadowMenu(int id) {

	switch(id) {
	case 0:
		resetShadowParameters();
		shadowParams.PCSS = true;
		shadowParams.SAT = false;
		shadowParams.kernelSize = 15;
		break;
	case 1:
		resetShadowParameters();
		shadowParams.SAVSM = true;
		break;
	case 2:
		resetShadowParameters();
		shadowParams.VSSM = true;
		shadowParams.useHierarchicalShadowMap = true;
		break;
	case 3:
		resetShadowParameters();
		shadowParams.ESSM = true;
		break;
	case 4:
		resetShadowParameters();
		shadowParams.MSSM = true;
		break;
	case 5:
		resetShadowParameters();
		shadowParams.RBSSM = true;
		shadowParams.useHierarchicalShadowMap = true;
		shadowParams.kernelSize = 7;
		break;
	case 6:
		resetShadowParameters();
		shadowParams.EDTSSM = true;
		shadowParams.useHierarchicalShadowMap = false;
		shadowParams.kernelSize = 15;
		break;
	default:
		break;
	}
}

void screenSpaceSoftShadowMenu(int id) {

	switch(id) {
	case 0:
		resetShadowParameters();
		shadowParams.SSPCSS = true;
		break;
	case 1:
		resetShadowParameters();
		shadowParams.SSABSS = true;
		shadowParams.kernelSize = 23;
		break;
	case 2:
		resetShadowParameters();
		shadowParams.SSSM = true;
		break;
	case 3:
		resetShadowParameters();
		shadowParams.SSRBSSM = true;
		shadowParams.useHierarchicalShadowMap = true;
		shadowParams.kernelSize = 23;
		break;
	case 4:
		resetShadowParameters();
		shadowParams.SSEDTSSM = true;
		break;
	default:
		break;
	}
}

void softShadowParametersMenu(int id) {

	switch(id) {
	case 0:
		changeKernelSizeOn = !changeKernelSizeOn;
		break;
	case 1:
		changeBlockerSearchSizeOn = !changeBlockerSearchSizeOn;
		break;
	default:
		break;
	}
		
}

void mainMenu(int id) {

	

}

void createMenu() {

	GLint accurateSoftShadowMenuID, plausibleSoftShadowMenuID, screenSpaceSoftShadowMenuID;
	GLint transformationMenuID, softShadowParametersMenuID, otherFunctionsMenuID;

	accurateSoftShadowMenuID = glutCreateMenu(accurateSoftShadowMenu);
		glutAddMenuEntry("Monte-Carlo Sampling", 0);
		glutAddMenuEntry("Adaptive Light Source Sampling", 1);
		glutAddMenuEntry("Revectorization-Based Adaptive Light Source Sampling", 2);
		glutAddMenuEntry("Adaptive Light Source Sampling (Lower Accuracy)", 3);
		
	plausibleSoftShadowMenuID = glutCreateMenu(plausibleSoftShadowMenu);
		glutAddMenuEntry("Percentage-Closer Soft Shadow Mapping", 0);
		glutAddMenuEntry("Summed-Area Variance Shadow Mapping", 1);
		glutAddMenuEntry("Variance Soft Shadow Mapping", 2);
		glutAddMenuEntry("Exponential Soft Shadow Mapping", 3);
		glutAddMenuEntry("Moment Soft Shadow Mapping", 4);
		glutAddMenuEntry("Revectorization-based Soft Shadow Mapping", 5);
		glutAddMenuEntry("Euclidean Distance Transform Soft Shadow Mapping", 6);
	
	screenSpaceSoftShadowMenuID = glutCreateMenu(screenSpaceSoftShadowMenu);
		glutAddMenuEntry("Screen-Space Percentage-Closer Soft Shadow Mapping", 0);
		glutAddMenuEntry("Screen-Space Anisotropic Blurred Soft Shadow Mapping", 1);
		glutAddMenuEntry("Separable Soft Shadow Mapping", 2);
		glutAddMenuEntry("Screen-Space Revectorization-based Soft Shadow Mapping", 3);
		glutAddMenuEntry("Screen-Space Euclidean Distance Transform Soft Shadow Mapping", 4);

	transformationMenuID = glutCreateMenu(transformationMenu);
		glutAddMenuEntry("Translation", 0);
		glutAddMenuEntry("Rotation", 1);
		glutAddMenuEntry("Light Translation [On/Off]", 2);
		glutAddMenuEntry("Camera Movement [On/Off]", 3);

	softShadowParametersMenuID = glutCreateMenu(softShadowParametersMenu);
		glutAddMenuEntry("Change Kernel Size", 0);
		glutAddMenuEntry("Change Blocker Search Size", 1);

	otherFunctionsMenuID = glutCreateMenu(otherFunctionsMenu);
		glutAddMenuEntry("Animation [On/Off]", 0);
		glutAddMenuEntry("Shadow Intensity [On/Off]", 1);
		glutAddMenuEntry("Print Data", 2);
		
	glutCreateMenu(mainMenu);
		glutAddSubMenu("Accurate Soft Shadow Mapping", accurateSoftShadowMenuID);
		glutAddSubMenu("Plausible Soft Shadow Mapping", plausibleSoftShadowMenuID);
		glutAddSubMenu("Screen-Space Soft Shadow Mapping", screenSpaceSoftShadowMenuID);
		glutAddSubMenu("Soft Shadow Parameters", softShadowParametersMenuID);
		glutAddSubMenu("Transformation", transformationMenuID);
		glutAddSubMenu("Other Functions", otherFunctionsMenuID);
		glutAttachMenu(GLUT_RIGHT_BUTTON);

}

void initGL(const char *configurationFile) {

	glClearColor(0.0f, 0.0f, 0.0f, 1.0);
	glShadeModel(GL_SMOOTH);
	glPixelStorei(GL_UNPACK_ALIGNMENT, 1);  

	if(textureArray[0] == 0)
		glGenTextures(2, textureArray);
	if(textures[0] == 0)
		glGenTextures(30, textures);
	if(frameBuffer[0] == 0)
		glGenFramebuffers(20, frameBuffer);
	if(sceneVBO[0] == 0)
		glGenBuffers(5, sceneVBO);
	if(sceneTextures[0] == 0)
		glGenTextures(4, sceneTextures);
	if(queryObject[0] == 0)
		glGenQueries(1, queryObject);

	scene = new Mesh();
	sceneLoader = new SceneLoader(configurationFile, scene);
	sceneLoader->load();
	 
	float centroid[3];
	lightSource = new LightSource();
	
	scene->computeCentroid(centroid);
	cameraEye[0] = sceneLoader->getCameraPosition()[0]; cameraEye[1] = sceneLoader->getCameraPosition()[1]; cameraEye[2] = sceneLoader->getCameraPosition()[2];
	cameraAt[0] = sceneLoader->getCameraAt()[0]; cameraAt[1] = sceneLoader->getCameraAt()[1]; cameraAt[2] = sceneLoader->getCameraAt()[2];
	cameraUp[0] = 0.0; cameraUp[1] = 0.0; cameraUp[2] = 1.0;
	lightSource->setAt(glm::vec3(sceneLoader->getLightAt()[0], sceneLoader->getLightAt()[1], sceneLoader->getLightAt()[2]));
	lightSource->setUp(glm::vec3(0.0, 0.0, 1.0));
	lightSource->setSize(16.0);
	
	uniformSampledLightSource = new UniformSampledLightSource(lightSource, 289.0);
	quadTreeLightSource = new QuadTreeLightSource(lightSource);

	resetShadowParameters();
	shadowParams.PCSS = true;
	shadowParams.useHierarchicalShadowMap = false;
	shadowParams.SAT = false;
	shadowParams.shadowMapWidth = shadowMapWidth;
	shadowParams.shadowMapHeight = shadowMapHeight;
	shadowParams.windowWidth = windowWidth;
	shadowParams.windowHeight = windowHeight;
	shadowParams.shadowIntensity = 0.25;
	shadowParams.blockerSearchSize = 7;
	shadowParams.kernelSize = 15;
	shadowParams.lightSourceRadius = lightSource->getSize()/2;
	shadowParams.blockerThreshold = 0.0075;
	shadowParams.filterThreshold = 1.0;
	shadowParams.maxSearch = 16;
	shadowParams.depthThreshold = sceneLoader->getDepthThreshold();
	shadowParams.HSMAlpha = sceneLoader->getHSMAlpha();
	shadowParams.HSMBeta = sceneLoader->getHSMBeta();

	bilateralFilter = new Filter();
	bilateralFilter->buildBilateralKernel(shadowParams.kernelSize);
	bilateralFilter->setSigmaColor(1.0); //SanMiguel 1, sigma 10
	bilateralFilter->setSigmaSpace(0.001); //SanMiguel 0.001

	myGLTextureViewer.loadQuad();
	if (!appOptions.offscreen)
		createMenu();

	if(scene->textureFromImage())
		for(int num = 0; num < scene->getNumberOfTextures(); num++)
			myGLTextureViewer.loadRGBTexture(scene->getTexture()[num]->getData(), sceneTextures, num, scene->getTexture()[num]->getWidth(), scene->getTexture()[num]->getHeight());

	// 289-layer texture arrays for accurate soft shadows are allocated lazily on first use.
	
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, SHADOW_MAP_COLOR, shadowMapWidth, shadowMapHeight);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, TEMP_SHADOW_MAP_COLOR, shadowMapWidth, shadowMapHeight);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, SAT_SHADOW_MAP_COLOR, shadowMapWidth, shadowMapHeight);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, HIERARCHICAL_SHADOW_MAP_COLOR, shadowMapWidth, shadowMapHeight);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, SOFT_SHADOW_MAP_COLOR, windowWidth, windowHeight);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, HARD_SHADOW_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST_MIPMAP_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, VERTEX_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, NORMAL_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, TEXTURE_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, PARTIAL_BLOCKER_SEARCH_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, QUAD_TREE_REPROJECTION_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, TEMP_VISIBILITY_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, VISIBILITY_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, CUDA_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	myGLTextureViewer.loadRGBATexture((float*)NULL, textures, CUDA_POSITION_MAP_COLOR, windowWidth, windowHeight, GL_NEAREST);
	
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, SHADOW_MAP_DEPTH, shadowMapWidth, shadowMapHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, TEMP_SHADOW_MAP_DEPTH, shadowMapWidth, shadowMapHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, SAT_SHADOW_MAP_DEPTH, shadowMapWidth, shadowMapHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, HIERARCHICAL_SHADOW_MAP_DEPTH, shadowMapWidth, shadowMapHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, SOFT_SHADOW_MAP_DEPTH, windowWidth, windowHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, HARD_SHADOW_MAP_DEPTH, windowWidth, windowHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, GBUFFER_MAP_DEPTH, windowWidth, windowHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, PARTIAL_BLOCKER_SEARCH_MAP_DEPTH, windowWidth, windowHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, QUAD_TREE_REPROJECTION_DEPTH, windowWidth, windowHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, VISIBILITY_MAP_DEPTH, windowWidth, windowHeight);
	myGLTextureViewer.loadDepthComponentTexture(NULL, textures, CUDA_MAP_DEPTH, windowWidth, windowHeight);
	
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[SHADOW_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[SHADOW_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[TEMP_SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[TEMP_SHADOW_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SAT_SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[SAT_SHADOW_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[SAT_SHADOW_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[SOFT_SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[SOFT_SHADOW_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[SOFT_SHADOW_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[HARD_SHADOW_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[HARD_SHADOW_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[HARD_SHADOW_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[GBUFFER_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[GBUFFER_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[VERTEX_MAP_COLOR], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[NORMAL_MAP_COLOR], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, textures[TEXTURE_MAP_COLOR], 0);
	GLenum bufs[3];
	bufs[0] = GL_COLOR_ATTACHMENT0;
	bufs[1] = GL_COLOR_ATTACHMENT1;
	bufs[2] = GL_COLOR_ATTACHMENT2;
	glDrawBuffers(3,bufs);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[PARTIAL_BLOCKER_SEARCH_MAP_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[PARTIAL_BLOCKER_SEARCH_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[PARTIAL_BLOCKER_SEARCH_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[QUAD_TREE_REPROJECTION_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[QUAD_TREE_REPROJECTION_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[QUAD_TREE_REPROJECTION_COLOR], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[TEMP_VISIBILITY_MAP_COLOR], 0);
	glDrawBuffers(2,bufs);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[VISIBILITY_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[VISIBILITY_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[VISIBILITY_MAP_COLOR], 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	
	glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer[CUDA_FRAMEBUFFER]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[CUDA_MAP_DEPTH], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[CUDA_MAP_COLOR], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[CUDA_POSITION_MAP_COLOR], 0);
	GLenum CUDABufferTemp[2];
	CUDABufferTemp[0] = GL_COLOR_ATTACHMENT0;
	CUDABufferTemp[1] = GL_COLOR_ATTACHMENT1;
	glDrawBuffers(2, CUDABufferTemp);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	cudaSetDevice(0);
	cudaGraphicsGLRegisterImage( &CUDAGraphicsResource[0], textures[CUDA_MAP_COLOR], GL_TEXTURE_2D, 0);
	cudaGraphicsGLRegisterImage( &CUDAGraphicsResource[1], textures[CUDA_POSITION_MAP_COLOR], GL_TEXTURE_2D, 0);

	pba2DInitialization(windowWidth, windowHeight);
	
}

void releaseGL() {

	glDeleteTextures(2, textureArray);
	glDeleteTextures(30, textures);
	glDeleteFramebuffers(20, frameBuffer);
	glDeleteBuffers(5, sceneVBO);
	glDeleteTextures(4, sceneTextures);
	glDeleteQueries(1, queryObject);
	
}

static bool selectTechnique(const char *name) {
	if (name == nullptr) {
		return true;
	}
	if (equalsIgnoreCase(name, "PCSS")) {
		plausibleSoftShadowMenu(0);
	} else if (equalsIgnoreCase(name, "SAVSM")) {
		plausibleSoftShadowMenu(1);
	} else if (equalsIgnoreCase(name, "VSSM")) {
		plausibleSoftShadowMenu(2);
	} else if (equalsIgnoreCase(name, "ESSM")) {
		plausibleSoftShadowMenu(3);
	} else if (equalsIgnoreCase(name, "MSSM")) {
		plausibleSoftShadowMenu(4);
	} else if (equalsIgnoreCase(name, "RBSSM")) {
		plausibleSoftShadowMenu(5);
	} else if (equalsIgnoreCase(name, "EDTSSM")) {
		plausibleSoftShadowMenu(6);
	} else if (equalsIgnoreCase(name, "SSPCSS")) {
		screenSpaceSoftShadowMenu(0);
	} else if (equalsIgnoreCase(name, "SSABSS")) {
		screenSpaceSoftShadowMenu(1);
	} else if (equalsIgnoreCase(name, "SSSM")) {
		screenSpaceSoftShadowMenu(2);
	} else if (equalsIgnoreCase(name, "SSRBSSM")) {
		screenSpaceSoftShadowMenu(3);
	} else if (equalsIgnoreCase(name, "SSEDTSSM")) {
		screenSpaceSoftShadowMenu(4);
	} else if (equalsIgnoreCase(name, "MonteCarlo")) {
		accurateSoftShadowMenu(0);
	} else if (equalsIgnoreCase(name, "AdaptiveSampling")) {
		accurateSoftShadowMenu(1);
	} else if (equalsIgnoreCase(name, "RBAdaptiveSampling")) {
		accurateSoftShadowMenu(2);
	} else {
		fprintf(stderr, "ERROR: Unknown technique \"%s\". Valid techniques: "
		                "PCSS, SAVSM, VSSM, ESSM, MSSM, RBSSM, EDTSSM, "
		                "SSPCSS, SSABSS, SSSM, SSRBSSM, SSEDTSSM, "
		                "MonteCarlo, AdaptiveSampling, RBAdaptiveSampling\n", name);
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
	glutCreateWindow("Soft Shadow Mapping");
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
	initShader("Shaders/SoftShadow/Image/Clear", CLEAR_IMAGE_SHADER);
	initShader("Shaders/SoftShadow/Image/Copy", COPY_IMAGE_SHADER);
	initShader("Shaders/Common/PhongShading", PHONG_SHADING_SHADER);
	initShader("Shaders/Common/GBuffer", GBUFFER_SHADER);
	initShader("Shaders/SoftShadow/HardShadow/HardShadow", HARD_SHADOW_SHADER);
	initShader("Shaders/SoftShadow/HardShadow/FilteredRBSM", RSMSS_SHADER);
	initShader("Shaders/SoftShadow/HardShadow/NonConservativeRBSM", SMSR_SHADER);
	initShader("Shaders/SoftShadow/HardShadow/Discontinuity", DISCONTINUITY_SHADER);
	initShader("Shaders/SoftShadow/Exponential", EXPONENTIAL_SHADER);
	initShader("Shaders/SoftShadow/Moments/Moments", MOMENT_SHADER);
	initShader("Shaders/SoftShadow/Moments/SATHorizontalPass", SAT_HORIZONTAL_PASS_SHADER);
	initShader("Shaders/SoftShadow/Moments/SATVerticalPass", SAT_VERTICAL_PASS_SHADER);
	initShader("Shaders/SoftShadow/Moments/PrepareMinMax", PREPARE_MIN_MAX_SHADER);
	initShader("Shaders/SoftShadow/Moments/MinMax", MIN_MAX_SHADER);
	initShader("Shaders/SoftShadow/ScreenSpace/PartialAverageBlockerDepth", PARTIAL_BLOCKER_SEARCH_SHADER);
	initShader("Shaders/SoftShadow/ScreenSpace/PartialShadowFiltering", PARTIAL_SHADOW_FILTERING_SHADER);
	initShader("Shaders/SoftShadow/ScreenSpace/ScreenSpacePenumbraSizeEstimation", SCREEN_SPACE_PENUMBRA_SIZE_ESTIMATION_SHADER);
	initShader("Shaders/SoftShadow/ScreenSpace/ScreenSpaceSoftShadow", SCREEN_SPACE_SOFT_SHADOW_SHADER);
	initShader("Shaders/SoftShadow/ScreenSpace/MeanFilter", MEAN_FILTER_SHADER);
	initShader("Shaders/SoftShadow/ScreenSpace/EdgeFilter", EDGE_FILTER_SHADER);
	initShader("Shaders/SoftShadow/QuadTree/Reprojection", QUAD_TREE_REPROJECTION_SHADER);
	initShader("Shaders/SoftShadow/QuadTree/Evaluation", QUAD_TREE_EVALUATION_SHADER);
	initShader("Shaders/SoftShadow/QuadTree/RevectorizationBasedReprojection", REVECTORIZATION_BASED_QUAD_TREE_REPROJECTION_SHADER);
	initShader("Shaders/SoftShadow/SoftShadow/PlausibleSoftShadow", PLAUSIBLE_SOFT_SHADOW_SHADER);
	initShader("Shaders/SoftShadow/SoftShadow/RBSSM", RBSSM_SHADER);
	initShader("Shaders/SoftShadow/SoftShadow/AccurateSoftShadow", ACCURATE_SOFT_SHADOW_SHADER);
	initShader("Shaders/SoftShadow/SoftShadow/RevectorizationBasedAccurateSoftShadow", REVECTORIZATION_BASED_ACCURATE_SOFT_SHADOW_SHADER);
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
	delete lightSource;
	delete uniformSampledLightSource;
	delete quadTreeLightSource;
	delete bilateralFilter;
	pba2DDeinitialization();
	releaseGL();
	return offscreenExitCode;

}
