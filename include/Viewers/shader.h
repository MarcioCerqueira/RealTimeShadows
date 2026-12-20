#include <cstdint>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#if defined(_WIN32)
	#include <io.h>
#else
	#include <unistd.h>
#endif
#include <GL/glew.h>

#if defined (__APPLE__) || defined(MACOSX)
	#include <GLUT/glut.h>
#else
	#include <GL/glut.h>
#endif

//
// Shader types
//
enum EShaderType : std::uint8_t {
    EVertexShader,
    EFragmentShader
};


int printOglError(const char *file, int line);

#define printOpenGLError() printOglError(__FILE__, __LINE__)

//
// Global handles for the currently active program object, with its two shader objects
//

extern GLuint ProgramObject;
extern GLuint VertexShaderObject;
extern GLuint FragmentShaderObject;

extern GLuint 	shaderVS; 
extern GLuint 	shaderFS; 
extern GLuint 	shaderProg[30];   // handles to objects
extern GLint  	linked;


// ***********************************************************************
// ***********************************************************************

int readShaderSource(const char *fileName, GLchar **vertexShader, GLchar **fragmentShader) ;

// ***********************************************************************
// ***********************************************************************
int installShaders(	const GLchar *shVertex,
                   	const GLchar *shFragment, 
					const int id);


// ***********************************************************************
// ** 
// ***********************************************************************

void getGlVersion( int *major, int *minor );

// ***********************************************************************
// ** 
// ***********************************************************************

void initShader(const char* shaderName, int id );


