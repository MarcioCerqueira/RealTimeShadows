#include "IO/OBJLoader.h"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace {

struct FaceCorner {
    int v = -1;
    int t = -1;
    int n = -1;
};

inline const char *skipWhitespace(const char *p) {
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)) != 0) {
        ++p;
    }
    return p;
}

inline bool parseFloat(const char *&p, float &out) {
    p = skipWhitespace(p);
    if (*p == '\0' || *p == '#') {
        return false;
    }
    char *endPtr = nullptr;
    out = std::strtof(p, &endPtr);
    if (endPtr == p) {
        return false;
    }
    p = endPtr;
    return true;
}

inline bool parseInt(const char *&p, int &out) {
    char *endPtr = nullptr;
    const long value = std::strtol(p, &endPtr, 10);
    if (endPtr == p) {
        return false;
    }
    out = static_cast<int>(value);
    p = endPtr;
    return true;
}

inline int resolveIndex(int rawIndex, std::size_t count) {
    if (rawIndex > 0) {
        return rawIndex - 1;
    }
    if (rawIndex < 0) {
        return static_cast<int>(count) + rawIndex;
    }
    return -1;
}

bool parseFaceCorner(const char *&p, std::size_t numVertices, std::size_t numTexcoords, std::size_t numNormals,
                     FaceCorner &corner) {
    p = skipWhitespace(p);
    if (*p == '\0' || *p == '#') {
        return false;
    }

    int rawV = 0;
    if (!parseInt(p, rawV)) {
        return false;
    }

    corner.v = resolveIndex(rawV, numVertices);
    corner.t = -1;
    corner.n = -1;

    if (*p == '/') {
        ++p;
        if (*p == '/') {
            // v//n
            ++p;
            int rawN = 0;
            if (parseInt(p, rawN)) {
                corner.n = resolveIndex(rawN, numNormals);
            }
        } else if (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)) == 0) {
            // v/t or v/t/n
            int rawT = 0;
            if (parseInt(p, rawT)) {
                corner.t = resolveIndex(rawT, numTexcoords);
            }
            if (*p == '/') {
                ++p;
                int rawN = 0;
                if (parseInt(p, rawN)) {
                    corner.n = resolveIndex(rawN, numNormals);
                }
            }
        }
    }

    // Advance past any trailing characters in this token (defensive)
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)) == 0) {
        ++p;
    }

    return true;
}

} // namespace

OBJModel loadOBJ(const std::string &filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("loadOBJ() failed: can't open data file \"" + filename + "\".");
    }

    OBJModel model;
    model.pathname = filename;

    std::string line;
    std::vector<FaceCorner> corners;
    corners.reserve(8);

    while (std::getline(file, line)) {
        const char *p = skipWhitespace(line.c_str());
        if (*p == '\0' || *p == '#') {
            continue;
        }

        if (p[0] == 'v') {
            if (std::isspace(static_cast<unsigned char>(p[1])) != 0) {
                // Vertex position (optional trailing vertex colors are ignored here)
                p += 2;
                float x = 0.0f;
                float y = 0.0f;
                float z = 0.0f;
                if (parseFloat(p, x) && parseFloat(p, y) && parseFloat(p, z)) {
                    model.vertices.push_back(x);
                    model.vertices.push_back(y);
                    model.vertices.push_back(z);
                }
            } else if (p[1] == 'n' && std::isspace(static_cast<unsigned char>(p[2])) != 0) {
                // Vertex normal
                p += 3;
                float nx = 0.0f;
                float ny = 0.0f;
                float nz = 0.0f;
                if (parseFloat(p, nx) && parseFloat(p, ny) && parseFloat(p, nz)) {
                    model.normals.push_back(nx);
                    model.normals.push_back(ny);
                    model.normals.push_back(nz);
                }
            } else if (p[1] == 't' && std::isspace(static_cast<unsigned char>(p[2])) != 0) {
                // Texture coordinate
                p += 3;
                float u = 0.0f;
                float v = 0.0f;
                if (parseFloat(p, u) && parseFloat(p, v)) {
                    model.texcoords.push_back(u);
                    model.texcoords.push_back(v);
                }
            }
        } else if (p[0] == 'f' && std::isspace(static_cast<unsigned char>(p[1])) != 0) {
            p += 2;
            corners.clear();
            const std::size_t vCount = model.numVertices();
            const std::size_t tCount = model.numTexcoords();
            const std::size_t nCount = model.numNormals();

            FaceCorner corner;
            while (parseFaceCorner(p, vCount, tCount, nCount, corner)) {
                corners.push_back(corner);
            }

            if (corners.size() >= 3) {
                for (std::size_t i = 2; i < corners.size(); i++) {
                    OBJTriangle tri;
                    tri.vIndices = {{corners[0].v, corners[i - 1].v, corners[i].v}};
                    tri.tIndices = {{corners[0].t, corners[i - 1].t, corners[i].t}};
                    tri.nIndices = {{corners[0].n, corners[i - 1].n, corners[i].n}};
                    model.triangles.push_back(tri);
                }
            }
        }
    }

    return model;
}
