#include "Scene/Mesh.h"

Mesh::Mesh() {
    pointCloud = NULL;
    normalVector = NULL;
    indices = NULL;
    textureCoords = NULL;
    textures = NULL;
    colors = NULL;
    colorsSize = 0;
    isTextureFromImage = false;
    numberOfTextures = 0;
}

Mesh::Mesh(int numberOfPoints, int numberOfTriangles) {

    pointCloud = new float[numberOfPoints * 3];
    normalVector = new float[numberOfPoints * 3];
    colors = new float[numberOfPoints * 3];
    indices = new int[numberOfTriangles * 3];
    textureCoords = NULL;
    textures = NULL;

    pointCloudSize = numberOfPoints * 3;
    indicesSize = numberOfTriangles * 3;
    textureCoordsSize = 0;
    colorsSize = numberOfPoints * 3;

    isTextureFromImage = false;
    numberOfTextures = 0;
}

Mesh::~Mesh() {

    delete[] pointCloud;
    delete[] normalVector;
    delete[] indices;
    if (textureCoordsSize > 0)
        delete[] textureCoords;
    if (colorsSize > 0)
        delete[] colors;
    if (isTextureFromImage)
        delete[] textures;
}

void Mesh::addObject(Mesh *mesh) {

    if (pointCloud == NULL) {

        pointCloudSize = mesh->getPointCloudSize();
        indicesSize = mesh->getIndicesSize();
        textureCoordsSize = mesh->getTextureCoordsSize();
        numberOfTextures = mesh->getNumberOfTextures();
        colorsSize = mesh->getColorsSize();

        pointCloud = new float[pointCloudSize];
        normalVector = new float[pointCloudSize];
        textureCoords = new float[textureCoordsSize];
        colors = new float[colorsSize];
        indices = new int[indicesSize];
        textures = new Image *[numberOfTextures];

        for (int point = 0; point < pointCloudSize; point++)
            pointCloud[point] = mesh->getPointCloud()[point];

        for (int point = 0; point < pointCloudSize; point++)
            normalVector[point] = mesh->getNormalVector()[point];

        for (int coord = 0; coord < textureCoordsSize; coord++)
            textureCoords[coord] = mesh->getTextureCoords()[coord];

        for (int color = 0; color < colorsSize; color++)
            colors[color] = mesh->getColors()[color];

        for (int index = 0; index < indicesSize; index++)
            indices[index] = mesh->getIndices()[index];

        for (int tex = 0; tex < numberOfTextures; tex++) {
            textures[tex] = new Image(mesh->getTexture()[tex]->getWidth(), mesh->getTexture()[tex]->getHeight(), 3);
            memcpy(textures[tex]->getData(), mesh->getTexture()[tex]->getData(),
                   mesh->getTexture()[tex]->getWidth() * mesh->getTexture()[tex]->getHeight() * 3 *
                       sizeof(unsigned char));
        }

        if (numberOfTextures > 0)
            isTextureFromImage = true;

    } else {

        int prevPointCloudSize = pointCloudSize;
        int prevTextureCoordsSize = textureCoordsSize;
        int prevColorsSize = colorsSize;
        int prevIndicesSize = indicesSize;
        int prevNumberOfTextures = numberOfTextures;

        float *prevPointCloud = new float[pointCloudSize];
        float *prevNormalVector = new float[pointCloudSize];
        float *prevTextureCoords = new float[textureCoordsSize];
        float *prevColors = new float[colorsSize];
        int *prevIndices = new int[indicesSize];
        Image **prevTextures = new Image *[numberOfTextures];

        for (int point = 0; point < pointCloudSize; point++)
            prevPointCloud[point] = pointCloud[point];

        for (int point = 0; point < pointCloudSize; point++)
            prevNormalVector[point] = normalVector[point];

        for (int coord = 0; coord < prevTextureCoordsSize; coord++)
            prevTextureCoords[coord] = textureCoords[coord];

        for (int color = 0; color < colorsSize; color++)
            prevColors[color] = colors[color];

        for (int index = 0; index < indicesSize; index++)
            prevIndices[index] = indices[index];

        for (int tex = 0; tex < prevNumberOfTextures; tex++) {
            prevTextures[tex] = new Image(textures[tex]->getWidth(), textures[tex]->getHeight(), 3);
            memcpy(prevTextures[tex]->getData(), textures[tex]->getData(),
                   textures[tex]->getWidth() * textures[tex]->getHeight() * 3 * sizeof(unsigned char));
        }

        delete[] pointCloud;
        delete[] normalVector;
        delete[] textureCoords;
        delete[] colors;
        delete[] indices;
        for (int tex = 0; tex < prevNumberOfTextures; tex++)
            delete textures[tex];
        delete[] textures;

        pointCloudSize = prevPointCloudSize + mesh->getPointCloudSize();
        textureCoordsSize = prevTextureCoordsSize + mesh->getTextureCoordsSize();
        colorsSize = prevColorsSize + mesh->getColorsSize();
        indicesSize = prevIndicesSize + mesh->getIndicesSize();
        numberOfTextures = prevNumberOfTextures + mesh->getNumberOfTextures();

        pointCloud = new float[pointCloudSize];
        normalVector = new float[pointCloudSize];
        textureCoords = new float[textureCoordsSize];
        colors = new float[colorsSize];
        indices = new int[indicesSize];
        textures = new Image *[numberOfTextures];

        for (int point = 0; point < prevPointCloudSize; point++)
            pointCloud[point] = prevPointCloud[point];

        for (int point = 0; point < prevPointCloudSize; point++)
            normalVector[point] = prevNormalVector[point];

        for (int coord = 0; coord < prevTextureCoordsSize; coord++)
            textureCoords[coord] = prevTextureCoords[coord];

        for (int color = 0; color < prevColorsSize; color++)
            colors[color] = prevColors[color];

        for (int index = 0; index < prevIndicesSize; index++)
            indices[index] = prevIndices[index];

        for (int tex = 0; tex < prevNumberOfTextures; tex++) {
            textures[tex] = new Image(prevTextures[tex]->getWidth(), prevTextures[tex]->getHeight(), 3);
            memcpy(textures[tex]->getData(), prevTextures[tex]->getData(),
                   prevTextures[tex]->getWidth() * prevTextures[tex]->getHeight() * 3 * sizeof(unsigned char));
        }

        for (int point = prevPointCloudSize; point < pointCloudSize; point++)
            pointCloud[point] = mesh->getPointCloud()[point - prevPointCloudSize];

        for (int point = prevPointCloudSize; point < pointCloudSize; point++)
            normalVector[point] = mesh->getNormalVector()[point - prevPointCloudSize];

        for (int coord = prevTextureCoordsSize; coord < textureCoordsSize; coord++)
            textureCoords[coord] = mesh->getTextureCoords()[coord - prevTextureCoordsSize];

        for (int color = prevColorsSize; color < colorsSize; color++)
            colors[color] = mesh->getColors()[color - prevColorsSize];

        for (int index = prevIndicesSize; index < indicesSize; index++)
            indices[index] = mesh->getIndices()[index - prevIndicesSize] + prevPointCloudSize / 3;

        for (int tex = prevNumberOfTextures; tex < numberOfTextures; tex++) {
            textures[tex] = new Image(mesh->getTexture()[tex - prevNumberOfTextures]->getWidth(),
                                      mesh->getTexture()[tex - prevNumberOfTextures]->getHeight(), 3);
            memcpy(textures[tex]->getData(), mesh->getTexture()[tex - prevNumberOfTextures]->getData(),
                   mesh->getTexture()[tex - prevNumberOfTextures]->getWidth() *
                       mesh->getTexture()[tex - prevNumberOfTextures]->getHeight() * 3 * sizeof(unsigned char));
        }

        if (numberOfTextures > 0)
            isTextureFromImage = true;

        delete[] prevPointCloud;
        delete[] prevNormalVector;
        delete[] prevIndices;
        delete[] prevTextureCoords;
        delete[] prevColors;
        for (int tex = 0; tex < prevNumberOfTextures; tex++)
            delete prevTextures[tex];
        delete[] prevTextures;
    }
}

void Mesh::computeNormals() {

    if (normalVector == NULL)
        normalVector = new float[pointCloudSize];

    std::vector<int> nb_seen;
    nb_seen.resize(pointCloudSize / 3);

    for (int i = 0; i < indicesSize; i += 3) {
        int a = indices[i + 0];
        int b = indices[i + 1];
        int c = indices[i + 2];
        glm::vec3 normal = glm::normalize(
            glm::cross(glm::vec3(pointCloud[b * 3 + 0], pointCloud[b * 3 + 1], pointCloud[b * 3 + 2]) -
                           glm::vec3(pointCloud[a * 3 + 0], pointCloud[a * 3 + 1], pointCloud[a * 3 + 2]),
                       glm::vec3(pointCloud[c * 3 + 0], pointCloud[c * 3 + 1], pointCloud[c * 3 + 2]) -
                           glm::vec3(pointCloud[a * 3 + 0], pointCloud[a * 3 + 1], pointCloud[a * 3 + 2])));

        int v[3];
        v[0] = a;
        v[1] = b;
        v[2] = c;
        for (int j = 0; j < 3; j++) {

            int cur_v = v[j];
            nb_seen[cur_v]++;
            if (nb_seen[cur_v] == 1) {
                normalVector[cur_v * 3 + 0] = normal.x;
                normalVector[cur_v * 3 + 1] = normal.y;
                normalVector[cur_v * 3 + 2] = normal.z;
            } else {
                normalVector[cur_v * 3 + 0] =
                    normalVector[cur_v * 3 + 0] * (1.0 - 1.0 / nb_seen[cur_v]) + normal.x * 1.0 / nb_seen[cur_v];
                normalVector[cur_v * 3 + 1] =
                    normalVector[cur_v * 3 + 1] * (1.0 - 1.0 / nb_seen[cur_v]) + normal.y * 1.0 / nb_seen[cur_v];
                normalVector[cur_v * 3 + 2] =
                    normalVector[cur_v * 3 + 2] * (1.0 - 1.0 / nb_seen[cur_v]) + normal.z * 1.0 / nb_seen[cur_v];
            }
        }
    }
}

void Mesh::computeCentroid(float *centroid) {

    for (int axis = 0; axis < 3; axis++)
        centroid[axis] = 0;

    for (int point = 0; point < pointCloudSize / 3; point++)
        for (int axis = 0; axis < 3; axis++)
            centroid[axis] += pointCloud[point * 3 + axis];

    const int numPoints = pointCloudSize / 3;
    if (numPoints > 0) {
        for (int axis = 0; axis < 3; axis++)
            centroid[axis] /= static_cast<float>(numPoints);
    }
}

void Mesh::loadOBJFile(const char *filename) {

    GLMmodel *model = glmReadOBJ(filename);

    pointCloudSize = model->numvertices * 3;
    indicesSize = model->numtriangles * 3;
    textureCoordsSize = model->numvertices * 3; // we use the last coordinate to select the proper texture for rendering

    pointCloud = new float[pointCloudSize];
    if (model->numnormals > 0)
        normalVector = new float[pointCloudSize];
    indices = new int[indicesSize];
    textureCoords = new float[textureCoordsSize];

    for (int point = 0; point < pointCloudSize / 3; point++) {

        pointCloud[point * 3 + 0] = model->vertices[(point + 1) * 3 + 0];
        pointCloud[point * 3 + 1] = model->vertices[(point + 1) * 3 + 1];
        pointCloud[point * 3 + 2] = model->vertices[(point + 1) * 3 + 2];
    }

    if (model->numnormals > 0) {

        for (int normal = 0; normal < pointCloudSize / 3; normal++) {

            normalVector[normal * 3 + 0] = model->normals[(normal + 1) * 3 + 0];
            normalVector[normal * 3 + 1] = model->normals[(normal + 1) * 3 + 1];
            normalVector[normal * 3 + 2] = model->normals[(normal + 1) * 3 + 2];
        }
    }

    for (int indice = 0; indice < indicesSize / 3; indice++) {

        indices[indice * 3 + 0] = model->triangles[indice].vindices[0] - 1;
        indices[indice * 3 + 1] = model->triangles[indice].vindices[1] - 1;
        indices[indice * 3 + 2] = model->triangles[indice].vindices[2] - 1;
    }

    if (model->numtexcoords > 0) {

        for (int triangle = 0; triangle < model->numtriangles; triangle++) {

            for (int index = 0; index < 3; index++) {

                int tCoord = model->triangles[triangle].tindices[index];
                int vCoord = model->triangles[triangle].vindices[index];
                textureCoords[(vCoord - 1) * 3 + 0] = model->texcoords[tCoord * 2 + 0];
                textureCoords[(vCoord - 1) * 3 + 1] = model->texcoords[tCoord * 2 + 1];
                textureCoords[(vCoord - 1) * 3 + 2] = 0;
            }
        }
    }

    glmDelete(model);
}

void Mesh::loadTexture(const char *filename, int ID) {

    textures = new Image *[1];
    textures[0] = new Image(filename);
    numberOfTextures++;
    isTextureFromImage = true;

    for (int coord = 0; coord < textureCoordsSize / 3; coord++)
        textureCoords[coord * 3 + 2] = ID;
}

void Mesh::loadColorFromOBJFile(const char *filename) {

    FILE *file;
    char buf[128];
    float temp[3];

    // Opening the OBJ file
    file = fopen(filename, "r");

    if (!file) {
        fprintf(stderr, "glmReadOBJ() failed: can't open file \"%s\".\n", filename);
        exit(1);
    }

    // Reading the OBJ file
    colorsSize = pointCloudSize;
    colors = new float[colorsSize];
    int numvertices = 0;

    while (fscanf(file, "%127s", buf) == 1) {
        switch (buf[0]) {
        case 'v':
            switch (buf[1]) {
            case '\0':
                if (fscanf(file, "%f %f %f %f %f %f", &temp[0], &temp[1], &temp[2], &colors[numvertices * 3 + 0],
                           &colors[numvertices * 3 + 1], &colors[numvertices * 3 + 2]) != 6) {
                    fclose(file);
                    return;
                }
                numvertices++;
                break;
            default:
                break;
            }
            break;
        default:
            break;
        }
    }

    fclose(file);
}

void Mesh::setBaseColor(float r, float g, float b) {

    colorsSize = pointCloudSize;
    colors = new float[colorsSize];

    for (int color = 0; color < colorsSize / 3; color++) {
        colors[color * 3 + 0] = r;
        colors[color * 3 + 1] = g;
        colors[color * 3 + 2] = b;
    }
}

void Mesh::translate(float x, float y, float z) {

    for (int point = 0; point < pointCloudSize / 3; point++) {

        pointCloud[point * 3 + 0] += x;
        pointCloud[point * 3 + 1] += y;
        pointCloud[point * 3 + 2] += z;
    }
}

void Mesh::scale(float x, float y, float z) {

    for (int point = 0; point < pointCloudSize / 3; point++) {

        pointCloud[point * 3 + 0] *= x;
        pointCloud[point * 3 + 1] *= y;
        pointCloud[point * 3 + 2] *= z;
    }
}

void Mesh::rotate(float x, float y, float z) {

    glm::mat4 rotationMatrix = glm::rotate(x, glm::vec3(1, 0, 0));
    rotationMatrix *= glm::rotate(y, glm::vec3(0, 1, 0));
    rotationMatrix *= glm::rotate(z, glm::vec3(0, 0, 1));
    rotationMatrix = glm::transpose(rotationMatrix);

    float rotX, rotY, rotZ;
    for (int point = 0; point < pointCloudSize / 3; point++) {

        rotX = pointCloud[point * 3 + 0] * rotationMatrix[0][0] + pointCloud[point * 3 + 1] * rotationMatrix[0][1] +
               pointCloud[point * 3 + 2] * rotationMatrix[0][2];
        rotY = pointCloud[point * 3 + 0] * rotationMatrix[1][0] + pointCloud[point * 3 + 1] * rotationMatrix[1][1] +
               pointCloud[point * 3 + 2] * rotationMatrix[1][2];
        rotZ = pointCloud[point * 3 + 0] * rotationMatrix[2][0] + pointCloud[point * 3 + 1] * rotationMatrix[2][1] +
               pointCloud[point * 3 + 2] * rotationMatrix[2][2];

        pointCloud[point * 3 + 0] = rotX;
        pointCloud[point * 3 + 1] = rotY;
        pointCloud[point * 3 + 2] = rotZ;

        rotX = normalVector[point * 3 + 0] * rotationMatrix[0][0] + normalVector[point * 3 + 1] * rotationMatrix[0][1] +
               normalVector[point * 3 + 2] * rotationMatrix[0][2];
        rotY = normalVector[point * 3 + 0] * rotationMatrix[1][0] + normalVector[point * 3 + 1] * rotationMatrix[1][1] +
               normalVector[point * 3 + 2] * rotationMatrix[1][2];
        rotZ = normalVector[point * 3 + 0] * rotationMatrix[2][0] + normalVector[point * 3 + 1] * rotationMatrix[2][1] +
               normalVector[point * 3 + 2] * rotationMatrix[2][2];

        normalVector[point * 3 + 0] = rotX;
        normalVector[point * 3 + 1] = rotY;
        normalVector[point * 3 + 2] = rotZ;
    }
}