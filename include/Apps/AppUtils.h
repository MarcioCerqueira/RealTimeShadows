#ifndef APP_UTILS_H
#define APP_UTILS_H

bool parseAppArguments(int argc, char **argv, const char *&configFile, const char *&outputImagePath);
void captureFramebufferAndExit(const char *outputImagePath, int &renderedFrames, int windowWidth, int windowHeight);
void calculateFPS(int &frameCount, int &currentTime, int &previousTime, float &fps);

#endif
