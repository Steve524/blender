# Blender in Blood

This folder holds the Blood ports of Blender's source files. The upstream C++ files stay
in place, unedited. The build uses a port instead of its C++ file when one exists.

## How it fits together

For the upstream file `source/blender/blenlib/intern/easing.cc`:

| File | Job |
|---|---|
| `blood/source/blender/blenlib/intern/easing.blood` | The code, in Blood |
| `blood/source/blender/blenlib/intern/easing.shim.cc` | Gives C++ callers the same functions as before, and calls Blood |

All `.blood` files build into one shared library, `blender_blood`. `blender_add_lib` swaps
in the shim wherever one exists, so no `CMakeLists.txt` needs editing to add a port.

`-DWITH_BLOOD=OFF` builds the original C++. Use it to compare the two.

## Get upstream changes

```sh
git fetch upstream main
git merge upstream/main
python tools/blood/port.py stale
```

Ports never edit upstream files, so they can't cause merge conflicts. Only the small hooks in
`CMakeLists.txt`, `build_files/cmake/macros.cmake`, `intern/cycles/cmake/macros.cmake` and
`extern/audaspace/CMakeLists.txt` can.

`stale` lists each port whose upstream file changed. For each one:

1. `python tools/blood/port.py diff blood/.../file.blood` shows what changed upstream.
2. Make the same change in the port.
3. `python tools/blood/port.py stamp blood/.../file.blood` records the new version.

If a port copies constants or helpers from another upstream file, name that file in a `port-uses` line,
written like `port-of`. `stale` then catches changes there too.

New upstream files build as C++ until someone ports them. `port.py status` shows progress.

## Port a file

1. Port the whole file. The shim replaces it, so it must define every symbol the file did.
2. Start the port with its stamp, then let `port.py stamp` fill in the id:
   `// port-of: source/blender/.../file.cc@0000000000000000000000000000000000000000`
3. Put the logic in plain Blood functions. Keep `@export("bld_...")` functions thin.
4. The shim includes `blender_blood.h`, which Blood generates, so signatures are type-checked.
5. Keep upstream's copyright line and license.
6. Prove it: run the C++ tests that cover the file with `WITH_BLOOD` on and off. If none
   do, compare both versions on the same inputs.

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
  versions in `std` are slower and round differently.
- Blood has no mutable globals. State stays with the C++ caller, or in `std.hot`.

## Needs

Blood 0.0.28 or newer and Clang 16 or newer. Windows x64 is tested most. Linux x64 builds with GCC 14.
