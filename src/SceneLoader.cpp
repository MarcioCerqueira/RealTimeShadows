#include "IO/SceneLoader.h"

#include <format>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

SceneLoader::SceneLoader(std::filesystem::path filename, Mesh &mesh) : filename(std::move(filename)), mesh(mesh) {}

void SceneLoader::load() {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error(
            std::format("SceneLoader::load() failed: can't open config file \"{}\".", filename.string()));
    }

    std::optional<Mesh> temp;
    int numberOfTextures = 0;

    std::string line;
    while (std::getline(file, line)) {
        std::istringstream split(line);
        std::string key;
        if (!(split >> key)) {
            continue;
        }

        const auto readVec3AndApply = [&](const auto &action) {
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            if (temp && (split >> x >> y >> z)) {
                action(*temp, x, y, z);
            }
        };

        if (key == "o") {
            if (std::string path; split >> path) {
                Mesh &created = temp.emplace();
                created.loadOBJFile(path);
                created.computeNormals();
            }
        } else if (key == "m") {
            if (std::string path; temp && (split >> path)) {
                numberOfTextures++;
                temp->loadTexture(path, numberOfTextures);
            }
        } else if (key == "s") {
            readVec3AndApply([](Mesh &target, float x, float y, float z) { target.scale(x, y, z); });
        } else if (key == "t") {
            readVec3AndApply([](Mesh &target, float x, float y, float z) { target.translate(x, y, z); });
        } else if (key == "r") {
            readVec3AndApply([](Mesh &target, float x, float y, float z) { target.rotate(x, y, z); });
        } else if (key == "+") {
            if (temp) {
                mesh.addObject(*temp);
                temp.reset();
            }
        } else if (key == "ve") {
            split >> cameraPosition.x >> cameraPosition.y >> cameraPosition.z;
        } else if (key == "va") {
            split >> cameraAt.x >> cameraAt.y >> cameraAt.z;
        } else if (key == "le") {
            split >> lightPosition.x >> lightPosition.y >> lightPosition.z;
        } else if (key == "la") {
            split >> lightAt.x >> lightAt.y >> lightAt.z;
        } else if (key == "cf") {
            if (std::string path; temp && (split >> path)) {
                temp->loadColorFromOBJFile(path);
            }
        } else if (key == "c") {
            readVec3AndApply([](Mesh &target, float r, float g, float b) { target.setBaseColor(r, g, b); });
        } else if (key == "d") {
            split >> depthThreshold;
        } else if (key == "ha") {
            split >> HSMAlpha;
        } else if (key == "hb") {
            split >> HSMBeta;
        }
    }
}
