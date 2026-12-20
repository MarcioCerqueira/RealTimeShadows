#include "IO/SceneLoader.h"

#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>

SceneLoader::SceneLoader(std::string filename, Mesh &mesh) : filename(std::move(filename)), mesh(mesh) {}

void SceneLoader::load() {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("SceneLoader::load() failed: can't open config file \"" + filename + "\".");
    }

    std::unique_ptr<Mesh> temp;
    int numberOfTextures = 0;

    std::string line;
    while (std::getline(file, line)) {
        std::istringstream split(line);
        std::string key;
        if (!(split >> key)) {
            continue;
        }

        if (key == "o") {
            std::string path;
            if (split >> path) {
                temp.reset(new Mesh());
                temp->loadOBJFile(path);
                temp->computeNormals();
            }
        } else if (key == "m") {
            std::string path;
            if (temp && (split >> path)) {
                numberOfTextures++;
                temp->loadTexture(path, numberOfTextures);
            }
        } else if (key == "s") {
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            if (temp && (split >> x >> y >> z)) {
                temp->scale(x, y, z);
            }
        } else if (key == "t") {
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            if (temp && (split >> x >> y >> z)) {
                temp->translate(x, y, z);
            }
        } else if (key == "r") {
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            if (temp && (split >> x >> y >> z)) {
                temp->rotate(x, y, z);
            }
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
            std::string path;
            if (temp && (split >> path)) {
                temp->loadColorFromOBJFile(path);
            }
        } else if (key == "c") {
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            if (temp && (split >> r >> g >> b)) {
                temp->setBaseColor(r, g, b);
            }
        } else if (key == "d") {
            split >> depthThreshold;
        } else if (key == "ha") {
            split >> HSMAlpha;
        } else if (key == "hb") {
            split >> HSMBeta;
        }
    }
}
