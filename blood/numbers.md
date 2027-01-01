# Numbers

Seconds, less is better. Measured on January 1, 2027 on Windows 11, on an Intel Core i9-14900K and an NVIDIA RTX 3080 Ti.

| | Bloodclay | Blender | |
|---|---|---|---|
| Adding 1,000 cubes with `bpy.ops` | **0.11** | 13.8 | 128 times as fast |
| Unwrapping 177,000 faces | **2.2** | 31.0 | 14 times |
| Cloth falling on a ball, 50 frames | **1.7** | 7.9 | 4.7 times |
| The same, and the cloth also touches itself | **2.4** | 12.6 | 5.3 times |
| Exporting a person with 30 face shapes as GLB, 1.3 GB | **6.5** | 31.2 | 4.8 times |
| Importing that person | **8.1** | 13.8 | 1.7 times |
| Automatic bone weights, 126,000 vertices | **1.2** | 5.1 | 4.4 times |
| Importing a building as GLB, 4,500 objects | **3.2** | 10.8 | 3.3 times |
| Importing the same building as OBJ, 24,500 objects | **8.4** | 17.6 | 2.1 times |
| Exporting it as USD | **7.7** | 18.0 | 2.3 times |
| Cloth job | **6.2** | 21.2 | 3.4 times |
| City job | **4.9** | 5.8 | 15% less |
| Terrain job | **5.4** | 6.2 | 13% less |
| Character job | **2.3** | 2.7 | 16% less |
| Mug job | 2.5 | 2.5 | same |
| All five jobs | **21.3** | 38.4 | 44% less |
| Only the final renders of the five jobs | 4.8 | 5.0 | about the same |

- **Blender** is the same source, built with `WITH_BLOOD=OFF` and otherwise the same options. It isn't the official download.
- **Bloodclay** is commit `e2392e6e80f`. The jobs ran with release 0.1.4, which doesn't have the faster imports and USD export yet.
- **A job** is what an agent does for one request: start Blender, build the scene, look at it three times, change it, render it with
  Cycles, save it, export a GLB and open the file again. The jobs are fixed scripts, so the time an AI model needs isn't in here.
- **How:** both versions took turns, one program at a time, and the order changed every round. The table has the median of 3 rounds.
  Sums are the median of the rounds' sums, so they can differ a little from adding up the rows. Other programs on the PC used 4 to 15%
  of the processor before each run, and more during 4 of the 60 runs of single steps.
- **Final renders** ran on the graphics card, like in the release. Blood doesn't make them faster.
- **The results are the same,** except for the last digits of bone weights and unwrapping, see "Good to know" in the
  [guide](README.md).
