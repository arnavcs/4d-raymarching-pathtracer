# 4D Raymarching Pathtracer

Arnav Kumar CS488 Final Project

## Description

The program generates a render of a 4D scene into a GIF.
The render consists of multiple frames, each representing a different camera position rendering the same scene.
We split the scene up into 3D hyperplane slices and have a camera image each slice using pathtracing.

There are several features of this renderer.
The renderer is a raymarching pathtracer which means that intersections are calculated with raymarching, and we use Monte Carlo integration to approximate the shading equation at our hit spots.
Scenes are specified using code with a sophisticated 4D object manipulation system that allows for custom specification of infinite tilings, objects with multiple materials, and rounding and onioning arbitrary geometries.
There is also support for microfacet BRDFs (specifically the GGX microfacet BRDF), ideal diffuse surfaces, specular mirror, and glass (with Fresnel refraction).
And finally, there is support for volumetric scattering in mediums like glass and air.

## Compilation and execution

The provided `./build.sh` script uses gcc to compile the program to the executable `./a.out`.
You can run this executable to write a render to `./render.gif`.

Optionally, you can run `./run.sh` which will first call `./build.sh`, then execute `./a.out` and finally open `./render.gif`.
I have set `./run.sh` to open the GIF using `kitten icat` but you can replace this with whatever GIF viewer you have (or just remove the line).

## Implementation

Please refer to my [[devlog]](https://arnavcs.github.io/projects/4d-raymarching-pathtracer/devlog.html) for more information.
Also, I submitted a file `./report.pdf` for information about technical details.

### Algorithms, data structures, complexities

There are a lot of data structures and decisions that had to be made when making this project.
I will only list significant ones here. More of the decisions on the devlog.

- The scene consists of a list of objects and a material for the air
- An object is a geometry and a map which maps points in space to a material
- A material can be one of many options, each with their own interactions
- A geometry specifies an SDF and the geoemtry could be a expressed as a modification of another geometry (like in the case of tiling or rounding)
- Distances to objects are calculated via the SDF to the object's geometry
- Normal directions are estimated using an estimate of the gradient of the SDF (it suffers from catastrophic cancellation, but to an extent that is acceptable, and nothing can be done about it)
- Use householder reflection matrices to get orthonormal bases where one component is a given vector
- Use maircofacet sampling strategies like GGX (modified for 4D)

### Platform and system dependence or independence, global constants, configurability

This code is system agnostic.

Global constants are at the beginning of the code and in all capitals.
There are some constants that should not be changed, which are all under the "mathematical constants" header.
Other constants which can be manipulated are under the "global options" header.

Each of them should be self explanatory and there are comments in the code for some of them.
I do not recommend changing any of the epsilon values though, since they were chosen after quite a bit of experimentation.

The other configurability is in the scene loading.
In the main function, we call one of the scene rendering functions.
There are also comments for recommended pathtracing global options in a comment beside the options.

Besides from this, the actual functions specify things like the extent of the camera, the objects in the scene, their materials, and the properties of the air.

### Input/output syntax, pre- and post-processing

This program requires no input.
All scene data is specified programmatically.

There is thus no pre-processing, and the only post-processing is median filtering if you choose to enable it.

### Data and code sources, the re-use and adaptation of existing code, any acknowledgment of external sources

All of the code written in `./main.cpp` is written by myself, except for the `Image` class, which I borrowed from Toshiya Hachisuka's raytracer and modified for my purposes.
I also acknowledge my use of the two libraries `./linalg.h` and `./gif.h` which were not libraries that I wrote.

### Caveats, bugs, cautions, assumptions

You should be careful to note that the way volumetric scattering is implemented requires all objects which serve as a medium of light to have a material map which is not defined based on normal values.
Additionally, glass objects should have a constant material map.
This is to say that there is no support for changing from glass to another material within the same object (unless the two parts of the object are disjoint).

Additionally, there is also the caveat that the way the object system is set up means that I have no knowledge of where light sources are, so pathtracing does not use NEE.

Also, it is worth stating that normal calculation suffers from catastrophic cancellation to some extent, but this is the nature of estimating the gradient.

Finally, it is important to note that due to the nature of raymarching, renders take a long time.
Additionally, it is much easier for a raymarching ray to die early compared to with raytracing intersections which makes scenes darker.
Increasing the ray marching step limit is problematic though, since the amount of time taken to render increases, and is not suitable for my personal computer.

## Objectives

Here are the achievements that I set out to complete.

As you can see, I have accomplished them all!
More information in the report file and in my [[devlog]](https://arnavcs.github.io/projects/4d-raymarching-pathtracer/devlog.html).

[X] Camera and 4D coordinate system setup
[X] Raymarching and hypersphere geometry with light source material
[X] Material specification system
[X] geometry infinite tiling, rounding, onioning, and transformations
[X] Path tracing with parallel computation
[X] Microfacet BRDF and Fresnel refraction
[X] Volumetric scattering
[X] Denoising

