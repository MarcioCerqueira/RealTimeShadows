#ifndef IMAGE_H
#define IMAGE_H

#include <stdlib.h>
#include <fstream>
#include <opencv2/opencv.hpp>

class Image
{
public:
	Image(int width, int height, int channels);
	Image(const char *filename);
	~Image();
	
	unsigned char* getData() { return data; }
	int getWidth() { return width; }
	int getHeight() { return height; }
	
private:
	unsigned char *data;
	int width;
	int height;
};
#endif