#include "Image.h"

Image::Image(int width, int height, int channels) {

	data = (unsigned char*)malloc(width * height * channels * sizeof(unsigned char));
	this->width = width;
	this->height = height;

}

Image::Image(const char *filename) {
	
	cv::Mat img = cv::imread(filename);
#if defined(CV_MAJOR_VERSION) && CV_MAJOR_VERSION < 3
	cv::cvtColor(img, img, CV_BGR2RGB);
#else
	cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
#endif
	data = (unsigned char*)malloc(img.cols * img.rows * img.channels() * sizeof(unsigned char));
	this->width = img.cols;
	this->height = img.rows;
	
	for(int pixel = 0; pixel < this->width * this->height * 3; pixel++)
		data[pixel] = img.ptr<unsigned char>()[pixel];

}

Image::~Image() {

	delete [] data;

}
