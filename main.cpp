// =======================================
// CS488 Final Project
// Arnav Kumar (20992400)
// 4D raymarching pathtracer
// =======================================

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "linalg.h"
#include "gif.h"
#include <iostream>
#include <algorithm>
#include <vector>
#include <stack>
#include <cfloat>
#include <variant>
#include <optional>
#include <limits>
#include <functional>
#include <random>
#include <stdint.h>

using namespace linalg::aliases;

/**************************/
/* mathematical constants */
/**************************/

const float PI         = 3.14159265358979f;
const float DEG_TO_RAD = PI / 180.0f;
const float RAD_TO_DEG = 180.0f / PI;

const float4 STD_I = float4(1.0f, 0.0f, 0.0f, 0.0f);
const float4 STD_J = float4(0.0f, 1.0f, 0.0f, 0.0f);
const float4 STD_K = float4(0.0f, 0.0f, 1.0f, 0.0f);
const float4 STD_L = float4(0.0f, 0.0f, 0.0f, 1.0f);

typedef float3 Colour;

const Colour RED     = Colour(1.0f, 0.0f, 0.0f);
const Colour GREEN   = Colour(0.0f, 1.0f, 0.0f);
const Colour BLUE    = Colour(0.0f, 0.0f, 1.0f);
const Colour YELLOW  = RED + GREEN;
const Colour CYAN    = GREEN + BLUE;
const Colour MAGENTA = BLUE + RED;
const Colour WHITE   = Colour(1.0f);
const Colour BLACK   = Colour(0.0f);

/******************/
/* global options */
/******************/

// rendering options
const int RENDER_WIDTH  = 512;
const int RENDER_HEIGHT = 384;
const int GIF_DELAY     = 1;

const bool STEP_LIMIT = true;
const int MAX_STEPS   = 1e4;

const bool PATHTRACE      = true;
const int NUM_SAMPLES     = 10;
const bool EXTINCTION     = false;  // requires PATHTRACE = true
const bool MEDIAN_DENOISE = false; // requires PATHTRACE = true

const float EPSILON          = 1e-7f;
const float MARCHING_EPSILON = 1e-2f;
const float GRADIENT_EPSILON = 1e-4f;
const float SHADING_EPSILON  = 1e-4f;
const float SMALLEST_STEP    = 1e-3f; // SMALLEST_STEP < MARCHING_EPSILON

// fixed camera parameters
const float ASPECT_RATIO     = float(RENDER_WIDTH / float(RENDER_HEIGHT));
const float FOV              = 45.0f;  // vertical field of view in degrees (from center bottom to center top)
const float FILM_HEIGHT      = 0.032f; // length of the film (from the center bottom to center top)
const float DISTANCE_TO_FILM = FILM_HEIGHT / (2.0f * tan(FOV * DEG_TO_RAD * 0.5f));

/************************/
/* random distributions */
/************************/

struct {
  std::random_device         randomDevice{};
  std::default_random_engine randomEngine{randomDevice()};

  std::uniform_real_distribution<float> standardUniformDist{};
  std::normal_distribution<float>       standardNormalDist{};
} randomToolbox;

float randUniform() {
    return randomToolbox.standardUniformDist(randomToolbox.randomEngine);
}

float randNormal() {
    return randomToolbox.standardNormalDist(randomToolbox.randomEngine);
}

float3 randUniform3() {
    return float3(randUniform(), randUniform(), randUniform());
}

float3 randNormal3() {
    return float3(randNormal(), randNormal(), randNormal());
}

float4 randNormal4() {
    return float4(randNormal(), randNormal(), randNormal(), randNormal());
}

float3 randBall() {
    float3 p = float3(1.0f);
    while (length2(p) > 1) 
        p = 2.0f * (randNormal3() - float3(0.5f));
    return p;
}

float3 randSphere() {
    float3 p = float3(0.0f);
    while (length2(p) < EPSILON) 
        p = randNormal3();
    return normalize(p);
}

float4 randHypersphere() {
    float4 p = float4(0.0f);
    while (length2(p) < EPSILON) 
        p = randNormal4();
    return normalize(p);
}

float randExp(float extinction) {
    if (extinction < EPSILON) return std::numeric_limits<float>::infinity();
    float u = randUniform();
    return -std::log(u) / extinction;
}

// GGX sample around STD_I
float4 randGGX(float alpha) {
    float e = randUniform();
    float3 sphereSample = randSphere();
    float4 groundSample = float4(0.0f, sphereSample.x, sphereSample.y, sphereSample.z);
    // note theta = atan(alpha * std::sqrt(e / (1 - e))) so tan(theta) = alpha * std::sqrt(e / (1 - e))
    // thus, since |groundSample| / |k * STD_I| = tan(theta), we see k = 1 / (alpha * std::sqrt(e / (1 - e)))
    return normalize(STD_I / (alpha * std::sqrt(e / (1 - e))) + groundSample); 
}

/*************/
/* utilities */
/*************/

// u onto v
float4 project(float4 u, float4 v) {
    float4 vn = normalize(v);
    return dot(u, vn) * vn;
}

float4x4 rotateAlong(int index1, int index2, float angleDegrees, float4x4 rotation) {
    float angleRadians = angleDegrees * DEG_TO_RAD;
    float4 n1 =  float(cos(angleRadians)) * rotation[index1] + float(sin(angleRadians)) * rotation[index2];
    float4 n2 = -float(sin(angleRadians)) * rotation[index1] + float(cos(angleRadians)) * rotation[index2];
    rotation[index1] = n1;
    rotation[index2] = n2;
    return rotation;
}

// the householder reflector matrix F satisfying F x = ||x|| STD_I
// since this is a reflector matrix, it is orthogonal and its own inverse
float4x4 householderReflector(float4 x) {
    float sign = (x.x > 0) ? 1.0f : -1.0f;
    float4 v = sign * length(x) * STD_I + x;
    float4x4 F = linalg::identity;
    F = F - 2 * outerprod(v, v) / dot(v, v);
    return -sign * F;
}

// image with a depth buffer
class Image {
public:
    std::vector<float3> pixels;
    std::vector<float> depths;
    int width = 0, height = 0;

    void resize(const int newWidth, const int newHeight) {
        this->pixels.resize(newWidth * newHeight);
        this->depths.resize(newWidth * newHeight);
        this->width = newWidth;
        this->height = newHeight;
    }

    void clear() {
        for (int j = 0; j < height; j++) {
            for (int i = 0; i < width; i++) {
                this->pixel(i, j) = float3(0.0f);
                this->depth(i, j) = 0.0f;
            }
        }
    }

    Image(int _width = 0, int _height = 0) {
        this->resize(_width, _height);
        this->clear();
    }

    bool valid(const int i, const int j) const {
        return (i >= 0) && (i < this->width) && (j >= 0) && (j < this->height);
    }

    float& depth(const int i, const int j) {
        return this->depths[i + j * width];
    }

    float3& pixel(const int i, const int j) {
        return this->pixels[i + j * width];
    }
};

float median(std::vector<float> &xs) {
    std::sort(xs.begin(), xs.end());
    if (xs.size() % 2 == 1) {
        return xs[xs.size() / 2];
    }
    int m = xs.size() / 2;
    return (xs[m-1] + xs[m]) / 2.0f;
}

float reinhardToneMapping(float r, float A = 1.0f) {
    r = A * r;
    return r / (r + 1);
}

/**********/
/* camera */
/**********/

// points towards basis[2]
// basis[0], basis[1] form screen directions (basis[0] right, basis[1] up)
struct Camera {
    float4 startPos, endPos;
    int currentFrame, lastFrame;
    float4x4 basis; // orthonormal
};

// {p | p = o + kd, k >= 0}
struct Ray {
    float4 o;
    float4 d; // normalized
};

Ray pixelRay(Camera camera, int x, int y) {
    float frameRatio = float(camera.currentFrame) / float(camera.lastFrame);
    float4 cameraPos = frameRatio * camera.startPos + (1-frameRatio) * camera.endPos;
    float u = (x + 0.5f) / RENDER_WIDTH  - 0.5f;
    float v = (y + 0.5f) / RENDER_HEIGHT - 0.5f;

    float4 px = cameraPos + DISTANCE_TO_FILM * camera.basis[2]
                          + ASPECT_RATIO * FILM_HEIGHT * u * camera.basis[0]
                          +                FILM_HEIGHT * v * camera.basis[1];
    return Ray{cameraPos, normalize(px - cameraPos)};
}

Ray randomPixelRay(Camera camera, int x, int y) {
    float frameRatio = float(camera.currentFrame) / float(camera.lastFrame);
    float4 cameraPos = frameRatio * camera.startPos + (1-frameRatio) * camera.endPos;
    float u = (x + randUniform()) / RENDER_WIDTH  - 0.5f;
    float v = (y + randUniform()) / RENDER_HEIGHT - 0.5f;

    float4 px = cameraPos + DISTANCE_TO_FILM * camera.basis[2]
                          + ASPECT_RATIO * FILM_HEIGHT * u * camera.basis[0]
                          +                FILM_HEIGHT * v * camera.basis[1];
    return Ray{cameraPos, normalize(px - cameraPos)};
}

/**********/
/* object */
/**********/

// ---
// geometry
// ---

struct Hypersphere {
    float radius;
};

struct Halfspace {
    float4 normal;
};

struct Hyperbox {
    float4 corner;
};

struct Translation;
struct Rotation;
struct Onion;
struct Round;
struct Tiling;

typedef std::variant<Hypersphere, Halfspace, Hyperbox, Translation, Rotation, Onion, Round, Tiling> Geometry;

struct Translation {
    float4 offset;
    Geometry *geometry;
};

struct Rotation {
    float4x4 inverse; // isometry
    Geometry *geometry;
};

struct Onion {
    float halfwidth;
    Geometry *geometry;
};

struct Round {
    float radius;
    Geometry *geometry;
};

typedef std::function<float4(float4)> TilingCellMap;

struct Tiling {
    TilingCellMap tilingCellMap;
    Geometry *geometry;
};

float sdf(Geometry geometry, float4 position) {
    if (std::holds_alternative<Hypersphere>(geometry)) {
        Hypersphere hypersphere = std::get<Hypersphere>(geometry);
        return length(position) - hypersphere.radius;
    } 
    if (std::holds_alternative<Halfspace>(geometry)) {
        Halfspace halfspace = std::get<Halfspace>(geometry);
        return dot(position, halfspace.normal);
    }
    if (std::holds_alternative<Hyperbox>(geometry)) {
        Hyperbox hyperbox = std::get<Hyperbox>(geometry);
        float4 q = abs(position) - hyperbox.corner;
        return length(max(q, float4(0.0f))) + std::min(0.0f, maxelem(q));
    }
    if (std::holds_alternative<Translation>(geometry)) {
        Translation translation = std::get<Translation>(geometry);
        return sdf(*(translation.geometry), position - translation.offset);
    }
    if (std::holds_alternative<Rotation>(geometry)) {
        Rotation rotation = std::get<Rotation>(geometry);
        return sdf(*(rotation.geometry), mul(rotation.inverse, position));
    }
    if (std::holds_alternative<Onion>(geometry)) {
        Onion onion = std::get<Onion>(geometry);
        return abs(sdf(*(onion.geometry), position)) - onion.halfwidth;
    }
    if (std::holds_alternative<Round>(geometry)) {
        Round round = std::get<Round>(geometry);
        return sdf(*(round.geometry), position) - round.radius;
    }
    if (std::holds_alternative<Tiling>(geometry)) {
        Tiling tiling = std::get<Tiling>(geometry);
        return sdf(*(tiling.geometry), position - tiling.tilingCellMap(position));
    }
    return std::numeric_limits<float>::max(); 
}

float4 surfaceNormal(Geometry geometry, float4 position) {
    return normalize(float4(sdf(geometry, position + GRADIENT_EPSILON * STD_I) - sdf(geometry, position - GRADIENT_EPSILON * STD_I),
                            sdf(geometry, position + GRADIENT_EPSILON * STD_J) - sdf(geometry, position - GRADIENT_EPSILON * STD_J),
                            sdf(geometry, position + GRADIENT_EPSILON * STD_K) - sdf(geometry, position - GRADIENT_EPSILON * STD_K),
                            sdf(geometry, position + GRADIENT_EPSILON * STD_L) - sdf(geometry, position - GRADIENT_EPSILON * STD_L)));
}

// ---
// material
// ---

struct Glass {
    float extinction; 
    float refractiveIndex;
};

struct Mirror {
    Colour tint;
};

struct Diffuse {
    Colour albedo;
    Colour emission;
};

struct Shiny {
    Colour fresnelReflectance;
    float roughness; // range [0.0f, 1.0f]
};

struct Light {
    Colour colour;
};

struct Air {
    float extinction;
};

typedef std::variant<Glass, Mirror, Diffuse, Shiny, Light, Air> Material;

// e + t * raytrace(r)
struct ShadeInfo {
    Colour emission, tint;
    Ray ray;
};

std::vector<ShadeInfo> shadeHit(Material material, float n1, float n2, float4 position, float4 normal, float4 rayDirection) {
    if (std::holds_alternative<Glass>(material) || std::holds_alternative<Air>(material)) {
        float c = -dot(normal, rayDirection);
        float r = n1 / n2;
        float discriminant = 1 - r*r * (1 - c*c);

        if (discriminant < 0) {
            return {ShadeInfo{BLACK, WHITE, 
                              Ray{position, rayDirection - 2 * project(rayDirection, normal)}}};
        }

        float R0 = ((n1 - n2) * (n1 - n2)) / ((n1 + n2) * (n1 + n2));
        float R = R0 + (1-R0) * std::pow(1 + dot(normal, rayDirection), 5);

	if (PATHTRACE) {
            if (randUniform() < R) {
                return {ShadeInfo{BLACK, WHITE, 
                                  Ray{position, rayDirection - 2 * project(rayDirection, normal)}}};
            } else {
                return {ShadeInfo{BLACK, WHITE, 
                                  Ray{position - 2 * MARCHING_EPSILON * normal, r * rayDirection + (r*c - std::sqrt(discriminant)) * normal}}};
            }
        } else {
            return {ShadeInfo{BLACK, Colour(R),
                              Ray{position, rayDirection - 2 * project(rayDirection, normal)}},
                    ShadeInfo{BLACK, Colour(1-R),
                              Ray{position - 2 * MARCHING_EPSILON * normal, r * rayDirection + (r*c - std::sqrt(discriminant)) * normal}}};
	}
    }

    if (std::holds_alternative<Mirror>(material)) {
        Mirror mirror = std::get<Mirror>(material);
        return {ShadeInfo{BLACK, 
                          mirror.tint, 
                          Ray{position, rayDirection - 2 * project(rayDirection, normal)}}};
    }

    if (std::holds_alternative<Diffuse>(material)) {
        if (!PATHTRACE) {
            return {};
        }

        Diffuse diffuse = std::get<Diffuse>(material);
        float4x4 bases = householderReflector(normal);
        float3 ballSample = randBall();
        float4 direction = mul(bases, float4(std::sqrt(1 - length2(ballSample)), 
                                             ballSample.x, ballSample.y, ballSample.z));

        return {ShadeInfo{diffuse.emission, diffuse.albedo, Ray{position, direction}}};
    }

    if (std::holds_alternative<Shiny>(material)) {
        if (!PATHTRACE) {
            return {};
        }

        Shiny shiny = std::get<Shiny>(material);
        float alpha = shiny.roughness * shiny.roughness;
        float k = alpha / 2;
        float4x4 bases = householderReflector(normal);

        float4 microfacetNormal;
        float4 reflectionDir;

	while (true) {
            float4 ggxSample = randGGX(alpha);
            microfacetNormal = normalize(mul(bases, ggxSample)); // should already be length 1

            reflectionDir = rayDirection - 2 * project(rayDirection, microfacetNormal);

            float nol = dot(normal, reflectionDir);
            float nov = dot(normal, -rayDirection);
            float geometricSchilckGGX = (nol / ((1 - k) * nol + k)) * (nov / ((1 - k) * nov + k));

            if (randUniform() <= geometricSchilckGGX) break;
	}

        Colour fresnelSchlick = shiny.fresnelReflectance 
                              + float(std::pow(1 + dot(rayDirection, microfacetNormal), 5)) * (WHITE - shiny.fresnelReflectance);

        return {ShadeInfo{BLACK, fresnelSchlick, Ray{position, reflectionDir}}};
    }

    if (std::holds_alternative<Light>(material)) {
        Light light = std::get<Light>(material);
        return {ShadeInfo{light.colour, BLACK, Ray{}}};
    }

    return {};
}

// args: position, normal
typedef std::function<Material(float4, float4)> MaterialMap;

// ---
// object
// ---

struct Object {
    Geometry geometry;
    MaterialMap materialMap;
};

// Important: it is assumed that every glass object does not rely on normal information for material mapping
float refractiveIndex(std::optional<Object> mObj, float4 position) {
    if (!mObj) return 1.0f;
    Material material = mObj.value().materialMap(position, STD_I);
    if (std::holds_alternative<Glass>(material)) 
        return std::get<Glass>(material).refractiveIndex;
    return 1.0f;
}

struct Scene {
    std::vector<Object> objects;
    Air air;
};

// this function is only intended for materials like glass or air; be careful to use it only if you are in either of those two
// Important: it is assumed that every glass object does not rely on normal information for material mapping
float extinction(float4 position, Scene scene) {
    Material material;
    bool inAir = true;

    for (Object obj : scene.objects) {
        float d = sdf(obj.geometry, position);
        if (d < 0) {
            material = obj.materialMap(position, STD_I); // dummy normal
            inAir = false;
        }
    }
    if (inAir) material = scene.air;

    if (std::holds_alternative<Glass>(material)) {
        return std::get<Glass>(material).extinction;
    }
    if (std::holds_alternative<Air>(material)) {
        return std::get<Air>(material).extinction;
    }
    return 0.0f;
}

/***************/
/* raymarching */
/***************/

struct RayInfo {
    Ray ray;
    float distanceAllocated, distanceLeft;
    Colour accColour, accTint;
    int steps;
};

Ray step(Ray ray, float dist) {
    return {ray.o + dist * (1 - EPSILON) * ray.d, ray.d};
}

Colour raymarch(Ray ray, Scene scene) {
    Colour acc = BLACK;
    std::stack<RayInfo> rayInfos;
    float da = EXTINCTION ? randExp(extinction(ray.o, scene)) 
                          : std::numeric_limits<float>::infinity();
    rayInfos.push({ray, da, da, BLACK, WHITE, 0});

    while (!rayInfos.empty()) {
        RayInfo rayInfo = rayInfos.top(); rayInfos.pop();
        float4 rayPosition  = rayInfo.ray.o;
        float4 rayDirection = rayInfo.ray.d;

        float enterDist = std::numeric_limits<float>::max();
        std::optional<Object> enterObj;
        float4 enterNormal;

        float exitDist = std::numeric_limits<float>::max();
        std::optional<Object> exitObj;
        float4 exitNormal;

        float stepSize;

        for (Object obj : scene.objects) {
            float d = sdf(obj.geometry, rayPosition);
            if (d >= 0) {
                if (enterDist > d) {
                    enterDist = d;
                    enterObj = obj;
                    enterNormal = surfaceNormal(obj.geometry, rayPosition);
                }
            } else {
                exitDist = -d;
                exitObj = obj;
                exitNormal = -surfaceNormal(obj.geometry, rayPosition);
            }
        }

        stepSize = std::max(std::min(enterDist, exitDist), SMALLEST_STEP);

        float n1 = refractiveIndex(exitObj, rayPosition);
        float n2 = refractiveIndex(enterObj, rayPosition);
        Material material;
        float4 normal;

        if (enterDist < MARCHING_EPSILON && dot(enterNormal, rayDirection) < 0) { 
            // we are entering some object
            material = enterObj.value().materialMap(rayPosition, enterNormal);
            normal = enterNormal;
        } else if (exitDist < MARCHING_EPSILON && dot(exitNormal, rayDirection) < 0) { 
            // we are exiting some object (not into another object)
            material = scene.air;
            normal = exitNormal;
        } else { 
            // we are marching forward
            if (STEP_LIMIT && rayInfo.steps >= MAX_STEPS) {
                acc += rayInfo.accColour;
                continue;
            }

            if (stepSize > rayInfo.distanceLeft) {
                rayInfo.ray = step(rayInfo.ray, rayInfo.distanceLeft);
                rayInfo.ray.d = randHypersphere();

                float sigma_t = extinction(rayInfo.ray.o, scene);
                rayInfo.accTint *= std::exp(-sigma_t * rayInfo.distanceAllocated);

                float da = EXTINCTION ? randExp(sigma_t) 
                                      : std::numeric_limits<float>::infinity();
                rayInfo.distanceAllocated = rayInfo.distanceLeft = da;
            } else {
                rayInfo.ray = step(rayInfo.ray, stepSize);
                rayInfo.distanceLeft -= stepSize;
            }
            ++rayInfo.steps; 
            rayInfos.push(rayInfo);
            continue;
        }

        std::vector<ShadeInfo> shadeInfos = shadeHit(material, n1, n2, rayPosition, normal, rayDirection);
        for (ShadeInfo shadeInfo : shadeInfos) {
            Colour c = rayInfo.accColour + rayInfo.accTint * shadeInfo.emission;
            Colour t = rayInfo.accTint * shadeInfo.tint;
            if (length2(t) < SHADING_EPSILON || (STEP_LIMIT && rayInfo.steps >= MAX_STEPS)) {
                acc += c;
                continue;
            }
            float da = EXTINCTION ? randExp(extinction(shadeInfo.ray.o, scene)) 
                                  : std::numeric_limits<float>::infinity();
            rayInfos.push({shadeInfo.ray, da, da, c, t, rayInfo.steps + 1});
        }
    }

    return acc;
}

/*************/
/* rendering */
/*************/

Image renderFrame(Scene scene, Camera camera) {
    Image frame(RENDER_WIDTH, RENDER_HEIGHT);
    frame.clear();
    #pragma omp parallel for schedule(dynamic, 1)
    for (int xy = 0; xy < RENDER_WIDTH * RENDER_HEIGHT; ++xy) {
        int x = xy % RENDER_WIDTH, y = xy / RENDER_WIDTH;
        if (PATHTRACE) {
            for (int sample = 0; sample < NUM_SAMPLES; ++sample) 
                frame.pixel(x, y) += (raymarch(randomPixelRay(camera, x, y), scene) / NUM_SAMPLES);
        } else {
            frame.pixel(x, y) = raymarch(pixelRay(camera, x, y), scene);
        }
    }
    return frame;
}

std::vector<Image> medianFilter(std::vector<Image> frames) {
    if (frames.empty()) return {};
    std::vector<Image> filteredFrames;
    int NUM_FRAMES = frames.size();

    for (int k = 0; k < NUM_FRAMES; ++k) {
        filteredFrames.push_back(Image(RENDER_WIDTH, RENDER_HEIGHT));
        for (int j = RENDER_HEIGHT - 1; j >= 0; --j) {
        for (int i = 0; i < RENDER_WIDTH; ++i) {
            std::vector<float> rValues, gValues, bValues;

            // find all neighbouring pixels
            int li = std::max(0, i-1), ri = std::min(RENDER_WIDTH-1, i+1);
            int lj = std::max(0, j-1), rj = std::min(RENDER_HEIGHT-1, j+1);
            int lk = std::max(0, k-1), rk = std::min(NUM_FRAMES-1, k+1);
            for (int ci = li; ci <= ri; ++ci) {
            for (int cj = lj; cj <= rj; ++cj) {
            for (int ck = lk; ck <= rk; ++ck) {
                rValues.push_back(frames[ck].pixel(ci, cj).x);
                gValues.push_back(frames[ck].pixel(ci, cj).y);
                bValues.push_back(frames[ck].pixel(ci, cj).z);
            }
            }
            }

            filteredFrames[k].pixel(i, j).x = median(rValues);
            filteredFrames[k].pixel(i, j).y = median(gValues);
            filteredFrames[k].pixel(i, j).z = median(bValues);
        }
        }
    }
    return filteredFrames;
}

void render(Scene scene, Camera camera, GifWriter gifWriter) {
    char fileName[1024] = "render.gif";
    std::vector<Image> frames;
    GifBegin(&gifWriter, fileName, RENDER_WIDTH, RENDER_HEIGHT, GIF_DELAY);

    // while (camera.currentFrame <= camera.lastFrame) {
        frames.push_back(renderFrame(scene, camera));
        printf("(Rendered frame %d of %d)\n", camera.currentFrame, camera.lastFrame);
        camera.currentFrame++;
    // }

    if (MEDIAN_DENOISE)
        frames = medianFilter(frames);

    for (Image &frame : frames) {
        unsigned char* buf = new unsigned char[frame.width * frame.height * 4];
        int k = 0;
        for (int j = frame.height - 1; j >= 0; j--) {
        for (int i = 0; i < frame.width; i++) {
            buf[k++] = (unsigned char)(255.0f * reinhardToneMapping(frame.pixel(i, j).x, 2.0f));
            buf[k++] = (unsigned char)(255.0f * reinhardToneMapping(frame.pixel(i, j).y, 2.0f));
            buf[k++] = (unsigned char)(255.0f * reinhardToneMapping(frame.pixel(i, j).z, 2.0f));
            buf[k++] = 255;
        }
        }
        GifWriteFrame(&gifWriter, buf, RENDER_WIDTH, RENDER_HEIGHT, GIF_DELAY);
        delete[] buf;
    }

    GifEnd(&gifWriter);
}

/************************/
/* setup and invokation */
/************************/

void materialTesting() {
    GifWriter gifWriter; 
    Scene scene;

    scene.air = Air{0.1f};

    MaterialMap wall = [](float4 p, float4 n) {
        float4 nn = 0.5f * n + float4(0.5f);

        Material m;
        if (abs(n.z) > 1 - EPSILON) m = Light{WHITE};
        else m = Diffuse{nn.x * RED + nn.y * GREEN + nn.w * BLUE, BLACK};
        return m;
    };

    MaterialMap mirror = [](float4 p, float4 n) {
        return Mirror{Colour(0.7f)};
    };

    MaterialMap rougherMetal = [](float4 p, float4 n) {
        return Shiny{0.3f * RED + 0.5f * WHITE, 1.0f};
    };

    MaterialMap shinierMetal = [](float4 p, float4 n) {
        return Shiny{0.3f * RED + 0.5f * WHITE, 0.25f};
    };

    MaterialMap glass = [](float4 p, float4 n) {
        return Glass{0.7f, 1.4f};
    };

    Geometry room   = Hyperbox{float4(3.0f, 1.5f, 4.0f, 2.0f)};
    Geometry roomT  = Translation{-2.0f * STD_K, &room};
    Geometry roomTO = Onion{0.1f, &roomT};

    Geometry box1  = Hyperbox{float4(0.3f, 0.5f, 0.3f, 0.3f)};
    Geometry box1T = Translation{float4(-1.9f, -1.0f, 0.f, 0.0f), &box1};

    Geometry box2  = Hyperbox{float4(0.3f, 0.5f, 0.3f, 0.3f)};
    Geometry box2T = Translation{float4(-0.7f, -1.0f, 0.f, 0.0f), &box2};

    Geometry ball1  = Hypersphere{0.4f};
    Geometry ball1T = Translation{float4(0.7f, -1.1f, 0.0f, 0.0f), &ball1};

    Geometry ball2  = Hypersphere{0.4f};
    Geometry ball2T = Translation{float4(1.9f, -1.1f, 0.0f, 0.0f), &ball2};

    scene.objects.push_back(Object{roomTO, wall});
    scene.objects.push_back(Object{box1T, mirror});
    scene.objects.push_back(Object{box2T, rougherMetal});
    scene.objects.push_back(Object{ball1T, shinierMetal});
    scene.objects.push_back(Object{ball2T, glass});

    Camera camera = {float4(0.0f, 0.0f, -5.0f, -0.5f), float4(0.0f, 0.0f, -5.0f, 0.5f), 0, 10, linalg::identity};

    render(scene, camera, gifWriter);
}

void roundedHyperbox() {
    GifWriter gifWriter; 
    Scene scene;

    scene.air = Air{0.0f};

    MaterialMap wall = [](float4 p, float4 n) {
        float4 nn = 0.5f * n + float4(0.5f);
        return Light{(nn.x + 0.5f * nn.z) * RED + (nn.y + 0.5f * nn.z) * GREEN + (0.25f * p.w + 0.5f) * BLUE};
    };

    MaterialMap glass = [](float4 p, float4 n) {
        return Glass{0.7f, 1.4f};
    };

    Geometry room   = Hyperbox{float4(2.0f, 1.5f, 4.0f, 2.0f)};
    Geometry roomT  = Translation{float4(0.0f, 0.0f, -2.0f, 0.0f), &room};
    Geometry roomTO = Onion{0.1f, &roomT};

    Geometry box    = Hyperbox{float4(0.5f)};
    Geometry boxR   = Rotation{inverse(rotateAlong(0, 3, 20, rotateAlong(1, 3, 45, rotateAlong(1, 2, 30, rotateAlong(0, 2, 30, linalg::identity))))), &box};
    Geometry boxRR  = Round{0.3f, &boxR};
    Geometry boxRRO = Onion{0.2f, &boxRR};

    scene.objects.push_back(Object{roomTO, wall});
    scene.objects.push_back(Object{boxRRO, glass});

    Camera camera = {float4(0.0f, 0.0f, -5.0f, -1.0f), float4(0.0f, 0.0f, -5.0f, 1.0f), 0, 20, linalg::identity};

    render(scene, camera, gifWriter);
}

void densestPacking() {
    GifWriter gifWriter; 
    Scene scene;

    scene.air = Air{0.0f};

    TilingCellMap d4Tiling = [](float4 p) {
        float4 tilingCell;

        int lx = std::ceil(p.x - 1.0f), rx = std::floor(p.x + 1.0f);
        int ly = std::ceil(p.y - 1.0f), ry = std::floor(p.y + 1.0f);
        int lz = std::ceil(p.z - 1.0f), rz = std::floor(p.z + 1.0f);
        int lw = std::ceil(p.w - 1.0f), rw = std::floor(p.w + 1.0f);
        lz = std::max(lz, 0); rz = std::max(rz, 0); // cut off points with negative z

        float distance2 = std::numeric_limits<float>::max();
        for (int x = lx; x <= rx; x++) {
        for (int y = ly; y <= ry; y++) {
        for (int z = lz; z <= rz; z++) {
        for (int w = lw; w <= rw; w++) {
            if ((x + y + z + w) % 2 != 0) continue;
            float4 candidate = float4(x, y, z, w);
            if (distance2 < length2(candidate - p)) continue;
            distance2 = length2(candidate - p);
            tilingCell = candidate;
        }}}}
        return tilingCell;
    };

    MaterialMap d4Shading = [d4Tiling](float4 p, float4 n) {
        std::vector<Colour> colours = {RED, GREEN, BLUE, YELLOW};
        int4 ip = apply([](float q) {return int(q);}, d4Tiling(p));
        int index = (11 * ip.x + 13 * ip.y + 17 * ip.z + 19 * ip.w) % (colours.size() + 1);
        if (index < 0) index += (colours.size() + 1);

        Material m;
        if (index == (int) colours.size()) m = Mirror{Colour(0.7f)};
        else m = Diffuse{colours[index], 0.2f * colours[index]};
        return m;
    };

    Geometry ball  = Hypersphere{1.0f / std::sqrt(2.0f)};
    Geometry ballT = Tiling{d4Tiling, &ball};
    scene.objects.push_back(Object{ballT, d4Shading});

    // Camera camera = {float4(0.0f, 0.0f, -5.0f, -1.0f), float4(0.0f, 0.0f, -5.0f, 1.0f), 0, 20, linalg::identity};
    Camera camera = {float4(0.0f, 0.0f, -5.0f, -1.0f), float4(0.0f, 0.0f, -5.0f, 1.0f), 4, 20, linalg::identity};

    render(scene, camera, gifWriter);
}

int main(int argc, const char* argv[]) {
    // materialTesting(); // recommed 32 samples, EXTINCTION, DENOISING
    // roundedHyperbox(); // recommed 32 samples, EXTINCTION, no DENOISING
    densestPacking();  // recommed 4 samples, no EXTINCTION, no DENOISING
}
