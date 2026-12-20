#include "Apps/AppUtils.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <GL/glew.h>
#include <GL/glut.h>
#include <opencv2/opencv.hpp>

bool parseAppArguments(int argc, char **argv, const char *&configFile, const char *&outputImagePath)
{
	if (argc < 2) {
		fprintf(stderr, "Usage: %s <scene_config_file> [--output <image_path>]\nExample: %s Configs/Armadillo.txt\n", argv[0], argv[0]);
		return false;
	}

	configFile = argv[1];
	for (int i = 2; i < argc; i++) {
		if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
			outputImagePath = argv[++i];
		} else {
			fprintf(stderr, "Unknown or incomplete option: %s\n", argv[i]);
			fprintf(stderr, "Usage: %s <scene_config_file> [--output <image_path>]\n", argv[0]);
			return false;
		}
	}

	return true;
}

void captureFramebufferAndExit(const char *outputImagePath, int &renderedFrames, int windowWidth, int windowHeight)
{
	if (outputImagePath == NULL)
		return;

	renderedFrames++;
	if (renderedFrames < 2)
		return;

	glFinish();
	glPixelStorei(GL_PACK_ALIGNMENT, 1);
	cv::Mat rgb(windowHeight, windowWidth, CV_8UC3);
	glReadPixels(0, 0, windowWidth, windowHeight, GL_RGB, GL_UNSIGNED_BYTE, rgb.data);

	cv::Mat flipped;
	cv::flip(rgb, flipped, 0);

	cv::Mat bgr;
#if defined(CV_MAJOR_VERSION) && CV_MAJOR_VERSION < 3
	cv::cvtColor(flipped, bgr, CV_RGB2BGR);
#else
	cv::cvtColor(flipped, bgr, cv::COLOR_RGB2BGR);
#endif

	if (!cv::imwrite(outputImagePath, bgr)) {
		fprintf(stderr, "ERROR: Failed to write output image to \"%s\"\n", outputImagePath);
		exit(1);
	}

	printf("Saved rendered frame to %s (%dx%d)\n", outputImagePath, windowWidth, windowHeight);
	fflush(stdout);
	exit(0);
}

void calculateFPS(int &frameCount, int &currentTime, int &previousTime, float &fps)
{
	frameCount++;
	currentTime = glutGet(GLUT_ELAPSED_TIME);

	int timeInterval = currentTime - previousTime;

	if (timeInterval > 1000) {
		fps = frameCount / (timeInterval / 1000.0f);
		previousTime = currentTime;
		frameCount = 0;

		printf("FPS: %f\n", fps);
	}
}
