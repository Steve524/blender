# Numbers

Seconds, less is better. Measured on December 31, 2026 on Windows 11, on an Intel Core i9-14900K.

| | Bloodclay | Blender | |
|---|---|---|---|
| Cloth falling on a ball, 50 frames | **1.6** | 7.8 | 4.9 times as fast |
| The same, and the cloth also touches itself | **2.5** | 12.8 | 5.2 times as fast |
| Cloth job | **7.0** | 21.8 | 3.1 times as fast |
| Terrain job | **8.7** | 9.1 | 5% less |
| City job | 11.8 | 11.8 | same |
| Mug job | 4.0 | 4.1 | same |
| Character job | 3.8 | 3.8 | same |
| All five jobs | **35.2** | 50.5 | 30% less |
| Only the final renders of the five jobs | 20.7 | 20.7 | same |

- **Blender** is the same source, built with `WITH_BLOOD=OFF` and otherwise the same options. It isn't the official download.
- **Bloodclay** is commit `90491f243c2`. Its files are the same as in release 0.1.0's source, `519b00c7ebb`.
- **A job** is what an agent does for one request: start Blender, build the scene, look at it three times, change it, render it with
  Cycles, save it, export a GLB and open the file again. The jobs are fixed scripts, so the time an AI model needs isn't in here.
- **The cloth** has 121 x 121 points. Both versions give exactly the same result.
- **How:** both versions took turns, and the order changed every round. The table has the median of 6 rounds for the two cloth
  rows at the top, and of 3 rounds for the jobs. Sums are the median of the rounds' sums, so they can differ a little from adding up the rows.
- **Renders ran on the processor.** The release uses an NVIDIA card if there is one, which is faster in both versions.
- Nearly everything that got faster is cloth. Other parts run in Blood too, and are about as fast as before.
