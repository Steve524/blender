# Blender in Blood

This folder holds the Blood ports of Blender's source files. The upstream C++ files stay
in place, unedited. The build uses a port instead of its C++ file when one exists.

## How it fits together

For the upstream file `source/blender/blenlib/intern/astar.cc`:

| File | Job |
|---|---|
| `blood/source/blender/blenlib/intern/astar.blood` | The code, in Blood |
| `blood/source/blender/blenlib/intern/astar.shim.cc` | Gives C++ callers the same functions as before, and calls Blood |

All `.blood` files build into one shared library, `blender_blood`. `blender_add_lib` swaps
in the shim wherever one exists, so no `CMakeLists.txt` needs editing to add a port.

`-DWITH_BLOOD=OFF` builds the original C++. `tools/blood/compare.py` compares the two.

One file isn't a port: `scripts/startup/blood_fast_cores.py`. On Windows it asks for the fast cores when Blender runs
without a window. Windows may keep it on the slow ones, which made renders take twice as long. If somebody sets
Blender's own `--qos`, that still decides. Bakes that Blender runs as a job, like ocean bakes, aren't covered.

## Get upstream changes

About 17 upstream commits a week change a file that has a port. A port doesn't change by itself, so make the
same change in it, then check that Blender still gives exactly the same results as the C++ code. These steps
need no other knowledge.

Run everything in the top folder of the repository. On Windows, use the "x64 Native Tools Command Prompt for
VS 2022", so CMake finds the compiler.

### 1. Merge

```sh
git remote add upstream https://github.com/blender/blender.git  # Only the first time.
git switch -c sync main
git fetch upstream main
git merge upstream/main
```

Ports never edit upstream files, so they can't cause merge conflicts. Only the small hooks in
`CMakeLists.txt`, `build_files/cmake/macros.cmake`, `intern/cycles/cmake/macros.cmake` and
`extern/audaspace/CMakeLists.txt` can, and our block at the top of `.github/README.md`. Keep both sides there.

Blender's trademark policy doesn't allow its name and logo on a modified version, so these files have ours. Keep ours there:
`release/datafiles/splash.png`, `blender.svg` and `blender_logo_large.svg` in `release/datafiles/icons_svg/`, the two icons and
`winblender.rc` in `release/windows/icons/`, the window title in `wm_window.cc` and the About title in `wm_splash_screen.cc`.

`bpy.ops` calls don't update the scene right away without a window, see `source/blender/python/intern/bpy_deferred_update.hh`.
It is called from `bpy_operator_function.cc`, `bpy_rna.cc`, `bpy_rna_context.cc` and `bpy_interface.cc` beside it. If upstream adds a new way for
Python to read Blender's data there, it needs a call too. After a merge, run `python tools/blood/deferred_update_test.py <blender>`.

Two more upstream files have a speedup that gives the same results, marked with `Bloodclay:`. If upstream changes that
code, keep theirs and add ours again only if it is still faster: `mesh_remap.cc` copies weights to clothes on all cores,
and `bmesh_interp.cc` skips work when there is nothing to interpolate, which bevels wait for. With `WITH_BLOOD=OFF` all
three speedups are off, so that build is still like upstream. `BLOOD_SPEEDUPS` in `blood/CMakeLists.txt` lists them.

Opening and exporting files with thousands of objects has speedups too, also marked with `Bloodclay:` and with the same
results. If upstream changes that code, treat them the same way:

- **USD export:** `usd_hierarchy_iterator.cc` defines all children of an object at once, and `usd_writer_abstract.cc` keeps
  the materials at their place in the file. `begin_children` in `abstract_hierarchy_iterator.cc` calls it.
- **OBJ import:** `obj_importer.cc` and `obj_import_mesh.cc` say which object came before. `IDSortHint` in `lib_id.cc` then
  finds the place of the next name without walking over the whole list.
- **Normals from NumPy:** `bpy_rna_array.cc` reads them directly from memory. GLB import waits for this most.
- **GLB import:** `imp/mesh.py` makes its temporary object only for skins, shape keys and add-ons that hook into it. This
  also runs with `WITH_BLOOD=OFF`, so `compare.py` can't see a difference here. Compare with upstream's file instead.

The glTF exporter in `scripts/addons_core/io_scene_gltf2` is edited too, and writes the same files in less than half the
time. Most of it is in our `blender/exp/fast_arrays.py`, and the `glb_export` checks compare the bytes with upstream's.
If upstream changes a function that we edited and it isn't clear how to keep both, take theirs. It reads the normals of
shape keys with `normals_split_get_vector`, which we added to `rna_key.cc` (marked with `Bloodclay:`).

### 2. Update the ports

```sh
python tools/blood/port.py stale
```

This lists the ports whose upstream file changed, and the checks to run for each. For every port on the list:

1. See what changed upstream since the port was written: `python tools/blood/port.py diff blood/.../file.blood`
   This can be several commits together, where a cleanup may hide a fix. `git log -p -5 -- source/.../file.cc`
   shows them one by one, with the reasons.
2. Make the same change in the port. Calculations are in `file.blood`, the rest is in `file.shim.cc` beside it.
   If only comments, the C++ style or names inside the file changed, there is nothing to do. Names in quotes do
   count, such as those of GPU shaders and their inputs. A wrong one still compiles.
   A call to another function counts too, even with the same arguments: `interpf` and `math::interpolate` take
   theirs in opposite order.
3. Record that the port is up to date: `python tools/blood/port.py stamp blood/.../file.blood`

Go on when it says `0 stale`. If a file was deleted or renamed, change the path in the `port-of` line and move the
port and its shim to the matching folder. If upstream removed the code, delete both.

### 3. Compare with the C++ code

This needs two builds: the original C++, and the one with the ports. Make them once, with the same options.
Like in a release, these leave Embree on and stop at no failed `assert`:

```sh
cmake -S . -B ../build_cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DWITH_GTESTS=ON -DWITH_ASSERT_RELEASE=OFF -DWITH_ASSERT_ABORT=OFF -DWITH_EMBREE=ON -DWITH_BLOOD=OFF
cmake -S . -B ../build_blood -G Ninja -DCMAKE_BUILD_TYPE=Release -DWITH_GTESTS=ON -DWITH_ASSERT_RELEASE=OFF -DWITH_ASSERT_ABORT=OFF -DWITH_EMBREE=ON -DWITH_BLOOD=ON
```

On Windows, Embree needs `lib/windows_x64/dpcpp`. If the build stops with `sycl9.lib : invalid or corrupt file`, that
folder only has placeholders of about 130 bytes. Fetch it: `git -C lib/windows_x64 lfs pull --include "dpcpp"`

To render on an NVIDIA card too, unpack CUDA 12.8 and the OptiX 8.0 headers anywhere, and add this to both. `sm_86` is
for RTX 30 cards. CMake switches off what it can't find, so look for "Cycles CUDA: Using" and "Cycles OptiX: Using":
`-DWITH_CYCLES_CUDA_BINARIES=ON -DCYCLES_CUDA_BINARIES_ARCH=sm_86 -DCUDA_TOOLKIT_ROOT_DIR=<cuda> -DCUDA_NVCC_EXECUTABLE=<cuda>/bin/nvcc.exe -DOPTIX_ROOT_DIR=<optix>`

First run only the checks for what changed. If files are missing, this stops and shows the
command that downloads them.

```sh
python tools/blood/compare.py ../build_cpp ../build_blood --since main
```

Then run everything, because a change can also break a port that calls the changed code:

```sh
python tools/blood/compare.py ../build_cpp ../build_blood
```

Both bring the builds up to date first. To choose the checks yourself, name them, or name a file:
`compare.py ../build_cpp ../build_blood sculpt tests blood/source/.../file.blood`.

### 4. Commit

Commit when it ends with `All good`. GitHub doesn't take upstream's new test images (LFS) on a fork, so push the
merge with `GIT_LFS_SKIP_PUSH=1 git push`. The images stay on projects.blender.org.

If it doesn't end that way:

| It says | What to do |
|---|---|
| `The build failed` | Fix the errors it lists. A shim that doesn't compile often needs the same change as its C++ file. |
| `DIFFERENT` | Compare C++ with itself: `compare.py ../build_cpp ../build_cpp mesh`. If the same case differs there, it says nothing about Blood: C++ itself is random, so take the case out of the check or make it stable. It may take a few tries to see that. If it never differs, the port is wrong. |
| `in both builds: ... FAILED` | The check is out of date because Blender changed, or an option is off in both builds. The line number is in `tools/blood/checks/`. For `tests` it is upstream's problem, and doesn't stop `All good`. |
| `in both builds: ... ERROR` | The program crashed, hung or ran nothing, so it checked nothing. Look in its log. |
| `SKIPPED`, `NOT fully checked` | What ran is the same, but this computer or both builds lack something that these cases need. The line says what. Turn the option on, or run the check on a computer that has it. |
| `refused by Blood` | A shim passed something that Blood doesn't allow, see "Rules that bite". |

Blood refuses a bad call by returning zero, which is easy to miss. If a result is different and you can't see why,
add `--log-traps` to list the refused calls. It rebuilds all shims.

### Good to know

- Each check is a Blender script in `tools/blood/checks/`. A port only counts as checked if one of them uses it.
- `CHECKS` in `port.py` says which checks belong to a port. In slice 10 we measured which functions the checks
  reach: about 1,310 of 1,575. The rest is only compared by reading it, or by hand.
- No check uses these ports. Try them by hand:
  - Drawing in the viewport: meshes (`mesh_extractors`, `gpu_vertex_format_normals`), annotations
    (`annotations_geom`), text in the interface (`bitmap_draw_2d`) and DDS images (`format_dds`).
  - Painting on textures (`pbvh_pixels_copy`, `pbvh_uv_islands`), and sculpting with dynamic topology, where C++ itself
    is random.
  - Hair curves brushes (`add_curves_on_mesh`, `curve_constraints`), and the fill tool of Grease Pencil (`fill`).
  - Colors in the text editor (`text_format`), and the scopes of the video editor (`sequencer_scopes`).
  - `md4c`, `fnmatch`, `trklt_region_tracker`, and `matrix_util` in Freestyle.
- Big parts that no check uses: painting with particles (`dynamicpaint_brush`), smoothing animation curves
  (`curve_smooth_fcurve`), blending masks (`mask_rasterize`), and reading stereo images (`stereoimbuf`).
- Compositor shims also start GPU shaders. The `compositor` check runs each node on the GPU too, but says `SKIPPED`
  on a computer without one. Then someone has to try the changed node with the GPU compositor.
- `tools/blood/compare_test.py` tests that a crashed or empty program can't pass. Run it after changing `compare.py`.
- If a port copies constants or helpers from another upstream file, name that file in a `port-uses` line, written
  like `port-of`. `stale` then catches changes there too.
- Automatic bone weights are one of two results that may differ from C++. `heat_solver.blood` solves the same equations in
  another way, which is about 5 times as fast for the whole step, and more exact. On normal meshes the difference is at
  most 0.000001, which its checks allow with `case_near`. C++ squares the equations first and can lose all digits on a
  tiny piece far from its bones, such as a button: it then gives no weight, or more than 1. Don't use `case_near` for
  other ports without asking.
- UV unwrapping is the other one, for islands with 500 vertices or more. `uv_solver.blood` makes the whole unwrap of a
  mesh with over 100,000 faces 5 to 14 times as fast, and is closer to the exact solution. The most we measured was
  0.000005 of the size of the island, on 126,000 faces, where C++ was off by that much. The checks allow 0.000001.
  Packing comes after it, and the last digits can make it put an island somewhere else. That was visible on 7 of 24 messy
  meshes with holes and a loose face, and on none of 30 clean ones. C++ does the same if one vertex moves by the last
  digit (8 of 24), so Steven allowed it. The `uv_dense_odd` checks compare the shapes of the islands instead. These use the
  solver of C++: smaller islands, ones far from the origin, and ones where the angles don't settle or the equations are
  close to having no solution. The last digits can turn those visibly. They can also decide which way a perfectly
  symmetric island is turned, such as a flat square. That never differed from C++ in about 300 tries, but it could.
- New upstream files build as C++ until someone ports them. `port.py status` shows progress.

## Port a file

1. Port the whole file. The shim replaces it, so it must define every symbol the file did.
2. Start the port with its stamp, then let `port.py stamp` fill in the id:
   `// port-of: source/blender/.../file.cc@0000000000000000000000000000000000000000`
3. Put the logic in plain Blood functions. Keep `@export("bld_...")` functions thin.
4. The shim includes `blender_blood.h`, which Blood generates, so signatures are type-checked.
5. Keep upstream's copyright line and license.
6. Prove it with `tools/blood/compare.py`, see "Get upstream changes". If no check uses the file, add a case
   to one. For a new folder, also add a line to `CHECKS` in `port.py`.

Rules that bite:

- `mut` slices and structs must not overlap any other argument. Blood traps if they do.
  Many Blender functions allow `r_out == in`, so copy the input in the shim.
- A slice must not claim bytes past the end of its string, or it can overlap another argument.
- Zero every struct before you pass it, even one that Blood only fills in: `Task task = {};`. Blood checks
  its `bool` and enum fields on entry, and traps on leftover memory.
- A trap returns zero to C++ instead of crashing. Don't let bad input reach Blood unnoticed.
- Each call from C++ costs about 8 ns. Keep loops on the Blood side, not in the shim. Port tiny
  functions together with the code that calls them, or they get slower.
- Set `BLOOD_CPU=x86-64-v2` when you time a port by hand. The build uses it, because Blender
  still supports CPUs without AVX2.
- For `sin`, `pow`, `exp` and similar, use `blender.libm`. It calls the C library, like C++ does. The
  versions in `std` are slower and round differently. If the base of `pow` is a constant power of two, hide it
  with `black_box()`: LLVM calls `exp2` instead, which rounds differently. The library must not import `exp2`.
- Keep the side effects of the C++ function: a cache that it fills, a tag, a flag. Later code can depend on them.
  Baking gave other last digits because its shim no longer cached the face normals.
- Blood has no mutable globals. State stays with the C++ caller, or in `std.hot`.

## Pack it for users

Only for Windows so far. Agents use it through the official Blender MCP server, in the Blood version from
[bloodclay-mcp](https://github.com/Steve524/bloodclay-mcp).

1. Get the real data files: `git lfs pull --include "assets,release,scripts"`
2. Build as above, but with `-DWITH_GTESTS=OFF` and without `CYCLES_CUDA_BINARIES_ARCH`, so that it covers all NVIDIA cards.
   Set `-DCMAKE_INSTALL_PREFIX=<folder>`, and build `install`.
3. Put Blood 0.0.30 first on the `PATH`. The server was made with that version, and others refuse to build it.
   Without installing it: unzip `blood-0.0.30-windows-x86_64.zip` from
   [its release](https://github.com/anomalyco/blood/releases/tag/v0.0.30), and add the `bin` folder in it to the `PATH`.
   If Clang isn't on the `PATH`, name it in `BLOOD_CC`.
4. `python tools/blood/agents/package.py <folder> <new output folder>` builds the server and makes the zip.
5. Unzip it somewhere else, run `setup.cmd`, and let an agent make something before you publish it.

## Needs

Blood 0.0.28 or newer and Clang 16 or newer. Windows x64 is tested most. Linux x64 builds with GCC 14.
