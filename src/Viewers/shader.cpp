#include "Viewers/shader.h"

//
// Print out the information log for a shader object
//
static void printShaderInfoLog(GLuint shader) {
    int infologLength = 0;
    int charsWritten = 0;
    GLchar *infoLog = nullptr;

    printOpenGLError();

    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &infologLength);

    printOpenGLError();

    if (infologLength > 0) {
        infoLog = static_cast<GLchar *>(malloc(infologLength));
        if (infoLog == nullptr) {
            printf("ERROR: Could not allocate InfoLog buffer\n");
            exit(1);
        }
        glGetShaderInfoLog(shader, infologLength, &charsWritten, infoLog);
        printf("Shader InfoLog:\n%s\n\n", infoLog);
        free(infoLog);
    }
    printOpenGLError();
}

//
// Print out the information log for a program object
//
static void printProgramInfoLog(GLuint program) {
    int infologLength = 0;
    int charsWritten = 0;
    GLchar *infoLog = nullptr;

    printOpenGLError();

    glGetProgramiv(program, GL_INFO_LOG_LENGTH, &infologLength);

    printOpenGLError();

    if (infologLength > 0) {
        infoLog = static_cast<GLchar *>(malloc(infologLength));
        if (infoLog == nullptr) {
            printf("ERROR: Could not allocate InfoLog buffer\n");
            exit(1);
        }
        glGetProgramInfoLog(program, infologLength, &charsWritten, infoLog);
        printf("Program InfoLog:\n%s\n\n", infoLog);
        free(infoLog);
    }
    printOpenGLError();
}

//
// File name convention:
//
// <fileName>.vert
// <fileName>.frag
//
static void resolveShaderPath(const char *fileName, EShaderType shaderType, char *outPath, size_t outSize) {
    const char *ext = nullptr;
    char candidate[1024];
    FILE *probe = nullptr;

    switch (shaderType) {
    case EVertexShader:
        ext = ".vert";
        break;
    case EFragmentShader:
        ext = ".frag";
        break;
    default:
        printf("ERROR: unknown shader file type\n");
        exit(1);
    }

    snprintf(candidate, sizeof(candidate), "%s%s", fileName, ext);
    probe = fopen(candidate, "r");
    if (probe != nullptr) {
        fclose(probe);
        snprintf(outPath, outSize, "%s", candidate);
        return;
    }

#ifdef RTS_SHADER_BASE_DIR
    snprintf(candidate, sizeof(candidate), "%s/%s%s", RTS_SHADER_BASE_DIR, fileName, ext);
    probe = fopen(candidate, "r");
    if (probe != nullptr) {
        fclose(probe);
        snprintf(outPath, outSize, "%s", candidate);
        return;
    }
#endif

    snprintf(outPath, outSize, "%s%s", fileName, ext);
}

static int shaderSize(const char *fileName, EShaderType shaderType) {
    int fd = -1;
    char name[1024];
    int count = -1;

    resolveShaderPath(fileName, shaderType, name, sizeof(name));

#ifdef _WIN32
    fd = _open(name, _O_RDONLY);
    if (fd != -1) {
        count = _lseek(fd, 0, SEEK_END) + 1;
        _close(fd);
    }
#else
    fd = open(name, O_RDONLY);
    if (fd != -1) {
        count = lseek(fd, 0, SEEK_END) + 1;
        close(fd);
    }
#endif

    return count;
}

static int readShader(const char *fileName, EShaderType shaderType, char *shaderText, int size) {
    FILE *fh = nullptr;
    char name[1024];
    int count = 0;

    resolveShaderPath(fileName, shaderType, name, sizeof(name));

    fh = fopen(name, "r");
    if (fh == nullptr) {
        return -1;
    }

    fseek(fh, 0, SEEK_SET);
    count = static_cast<int>(fread(shaderText, 1, size, fh));
    shaderText[count] = '\0';

    if (ferror(fh) != 0) {
        count = 0;
    }

    fclose(fh);
    return count;
}

int readShaderSource(const char *fileName, GLchar **vertexShader, GLchar **fragmentShader) {
    int vSize = shaderSize(fileName, EVertexShader);
    int fSize = shaderSize(fileName, EFragmentShader);

    if ((vSize == -1) || (fSize == -1)) {
        fprintf(stderr, "ERROR: Cannot determine size of shader %s\n", fileName);
        exit(1);
    }

    *vertexShader = static_cast<GLchar *>(malloc(vSize));
    *fragmentShader = static_cast<GLchar *>(malloc(fSize));
    if (*vertexShader == nullptr || *fragmentShader == nullptr) {
        free(*vertexShader);
        free(*fragmentShader);
        *vertexShader = nullptr;
        *fragmentShader = nullptr;
        fprintf(stderr, "ERROR: Out of memory reading shader %s\n", fileName);
        exit(1);
    }

    if (readShader(fileName, EVertexShader, *vertexShader, vSize) <= 0) {
        fprintf(stderr, "ERROR: Cannot read shader file %s.vert\n", fileName);
        free(*vertexShader);
        free(*fragmentShader);
        *vertexShader = nullptr;
        *fragmentShader = nullptr;
        return 0;
    }
    if (readShader(fileName, EFragmentShader, *fragmentShader, fSize) <= 0) {
        fprintf(stderr, "ERROR: Cannot read shader file %s.frag\n", fileName);
        free(*vertexShader);
        free(*fragmentShader);
        *vertexShader = nullptr;
        *fragmentShader = nullptr;
        return 0;
    }

    return 1;
}

static GLuint compileAndLinkProgram(const GLchar *shVertex, const GLchar *shFragment) {
    GLint vertCompiled = 0;
    GLint fragCompiled = 0;
    GLint linked = 0;

    GLuint vertexShader = glCreateShader(GL_VERTEX_SHADER);
    GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);

    glShaderSource(vertexShader, 1, &shVertex, nullptr);
    glShaderSource(fragmentShader, 1, &shFragment, nullptr);

    glCompileShader(vertexShader);
    printOpenGLError();
    glGetShaderiv(vertexShader, GL_COMPILE_STATUS, &vertCompiled);
    printShaderInfoLog(vertexShader);

    glCompileShader(fragmentShader);
    printOpenGLError();
    glGetShaderiv(fragmentShader, GL_COMPILE_STATUS, &fragCompiled);
    printShaderInfoLog(fragmentShader);

    if (vertCompiled == 0 || fragCompiled == 0) {
        glDeleteShader(vertexShader);
        glDeleteShader(fragmentShader);
        return 0;
    }

    GLuint program = glCreateProgram();
    glAttachShader(program, vertexShader);
    glAttachShader(program, fragmentShader);

    glLinkProgram(program);
    printOpenGLError();
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    printProgramInfoLog(program);

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);

    if (linked == 0) {
        glDeleteProgram(program);
        return 0;
    }

    return program;
}

int printOglError(const char *file, int line) {
    GLenum glErr = GL_NO_ERROR;
    int retCode = 0;

    glErr = glGetError();
    while (glErr != GL_NO_ERROR) {
        printf("glError in file %s @ line %d: %s\n", file, line, gluErrorString(glErr));
        retCode = 1;
        glErr = glGetError();
    }
    return retCode;
}

void getGlVersion(int *major, int *minor) {
    const char *verstr = reinterpret_cast<const char *>(glGetString(GL_VERSION));
    if ((verstr == nullptr) || (sscanf(verstr, "%d.%d", major, minor) != 2)) {
        *major = *minor = 0;
        fprintf(stderr, "Invalid GL_VERSION format!!!\n");
    }
}

GLuint loadShaderProgram(const char *shaderName) {
    static bool versionChecked = false;
    if (!versionChecked) {
        int glMajor = 0;
        int glMinor = 0;
        getGlVersion(&glMajor, &glMinor);
        printf("GL_VERSION major=%d minor=%d\n", glMajor, glMinor);
        if (glMajor < 2) {
            fprintf(stderr, "ERROR: Support for OpenGL 2.0 is required for this demo...exiting\n");
            exit(1);
        }
        versionChecked = true;
    }

    GLchar *vertexShaderSource = nullptr;
    GLchar *fragmentShaderSource = nullptr;
    if (readShaderSource(shaderName, &vertexShaderSource, &fragmentShaderSource) == 0) {
        fprintf(stderr, "ERROR: Failed to read shader %s\n", shaderName);
        exit(1);
    }

    GLuint program = compileAndLinkProgram(vertexShaderSource, fragmentShaderSource);
    free(vertexShaderSource);
    free(fragmentShaderSource);

    if (program == 0) {
        fprintf(stderr, "ERROR: Failed to compile/link shader %s\n", shaderName);
        exit(1);
    }

    glUseProgram(0);
    return program;
}
