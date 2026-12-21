#include "IO/OBJLoader.h"

#include <cctype>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>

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

inline std::optional<float> parseFloat(const char *&p) {
    p = skipWhitespace(p);
    if (*p == '\0' || *p == '#') {
        return std::nullopt;
    }
    char *endPtr = nullptr;
    const float value = std::strtof(p, &endPtr);
    if (endPtr == p) {
        return std::nullopt;
    }
    p = endPtr;
    return value;
}

inline std::optional<int> parseInt(const char *&p, const char *end) {
    int value = 0;
    if (const auto [ptr, ec] = std::from_chars(p, end, value); ec == std::errc{}) {
        p = ptr;
        return value;
    }
    return std::nullopt;
}

constexpr int resolveIndex(int rawIndex, std::size_t count) noexcept {
    if (rawIndex > 0) {
        return rawIndex - 1;
    }
    if (rawIndex < 0) {
        return static_cast<int>(count) + rawIndex;
    }
    return -1;
}

std::optional<FaceCorner> parseFaceCorner(const char *&p, const char *end, std::size_t numVertices,
                                          std::size_t numTexcoords, std::size_t numNormals) {
    p = skipWhitespace(p);
    if (*p == '\0' || *p == '#') {
        return std::nullopt;
    }

    FaceCorner corner;
    if (const auto rawV = parseInt(p, end); rawV) {
        corner.v = resolveIndex(*rawV, numVertices);
    } else {
        return std::nullopt;
    }

    if (*p == '/') {
        ++p;
        if (*p == '/') {
            // v//n
            ++p;
            if (const auto rawN = parseInt(p, end); rawN) {
                corner.n = resolveIndex(*rawN, numNormals);
            }
        } else if (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)) == 0) {
            // v/t or v/t/n
            if (const auto rawT = parseInt(p, end); rawT) {
                corner.t = resolveIndex(*rawT, numTexcoords);
            }
            if (*p == '/') {
                ++p;
                if (const auto rawN = parseInt(p, end); rawN) {
                    corner.n = resolveIndex(*rawN, numNormals);
                }
            }
        }
    }

    // Advance past any trailing characters in this token (defensive)
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)) == 0) {
        ++p;
    }

    return corner;
}

} // namespace

OBJModel loadOBJ(const std::filesystem::path &filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("loadOBJ() failed: can't open data file \"" + filename.string() + "\".");
    }

    OBJModel model;
    model.pathname = filename;

    std::string line;
    std::vector<FaceCorner> corners;
    corners.reserve(8);

    while (std::getline(file, line)) {
        const char *const lineEnd = line.data() + line.size();
        const char *p = skipWhitespace(line.c_str());
        if (*p == '\0' || *p == '#') {
            continue;
        }

        if (p[0] == 'v') {
            if (std::isspace(static_cast<unsigned char>(p[1])) != 0) {
                // Vertex position (optional trailing vertex colors are ignored here)
                p += 2;
                const auto x = parseFloat(p);
                const auto y = parseFloat(p);
                const auto z = parseFloat(p);
                if (x && y && z) {
                    model.vertices.push_back(*x);
                    model.vertices.push_back(*y);
                    model.vertices.push_back(*z);
                }
            } else if (p[1] == 'n' && std::isspace(static_cast<unsigned char>(p[2])) != 0) {
                // Vertex normal
                p += 3;
                const auto nx = parseFloat(p);
                const auto ny = parseFloat(p);
                const auto nz = parseFloat(p);
                if (nx && ny && nz) {
                    model.normals.push_back(*nx);
                    model.normals.push_back(*ny);
                    model.normals.push_back(*nz);
                }
            } else if (p[1] == 't' && std::isspace(static_cast<unsigned char>(p[2])) != 0) {
                // Texture coordinate
                p += 3;
                const auto u = parseFloat(p);
                const auto v = parseFloat(p);
                if (u && v) {
                    model.texcoords.push_back(*u);
                    model.texcoords.push_back(*v);
                }
            }
        } else if (p[0] == 'f' && std::isspace(static_cast<unsigned char>(p[1])) != 0) {
            p += 2;
            corners.clear();
            const std::size_t vCount = model.numVertices();
            const std::size_t tCount = model.numTexcoords();
            const std::size_t nCount = model.numNormals();

            while (const auto corner = parseFaceCorner(p, lineEnd, vCount, tCount, nCount)) {
                corners.push_back(*corner);
            }

            if (corners.size() >= 3) {
                for (std::size_t i = 2; i < corners.size(); i++) {
                    model.triangles.push_back(
                        OBJTriangle{.vIndices = std::array{corners[0].v, corners[i - 1].v, corners[i].v},
                                    .tIndices = std::array{corners[0].t, corners[i - 1].t, corners[i].t},
                                    .nIndices = std::array{corners[0].n, corners[i - 1].n, corners[i].n}});
                }
            }
        }
    }

    return model;
}
