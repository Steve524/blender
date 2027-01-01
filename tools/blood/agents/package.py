# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Packs an installed Windows build, the official Blender MCP server and our settings into one zip.

    python tools/blood/agents/package.py <installed Blender folder> <new output folder>

Needs git, and a network for the server and its Python packages.
"""

import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
SERVER = "https://projects.blender.org/lab/blender_mcp.git"
SERVER_COMMIT = "dbbf836ad4"  # What we tested. Check that the edits below still fit before you change it.
NAME = "bloodclay-windows-x64"

# On Windows, a background Blender that shares the server's input hangs. Reported there as #42, fixed by their PR #48.
HANG = ("            capture_output=True,\n", "            capture_output=True,\n            stdin=subprocess.DEVNULL,\n")
# Variables stay from one call to the next. Agents often count on that, and otherwise write their helpers again.
KEEP_VARIABLES = (
    '''    namespace: dict[str, object] = {"result": {}}
''',
    '''    namespace: dict[str, object] = {} if strict_json else _kept_variables
    _drop_unsafe_variables(namespace)
    namespace["result"] = {}
''')
KEPT_VARIABLES = (
    '''def _execute_code(
''',
    '''# Only for code that agents write. The tools of this server always start empty.
_kept_variables: dict[str, object] = {}


def _drop_unsafe_variables(namespace: dict[str, object]) -> None:
    """
    Python notices if an object or mesh is gone, but not always if a part of one is, such as a vertex.
    """
    import bmesh
    import bpy
    unsafe = (bpy.types.bpy_struct, bpy.types.bpy_prop_collection, bpy.types.bpy_prop_array, bmesh.types.BMesh)
    for name in [name for name, value in namespace.items()
                 if isinstance(value, unsafe) and not isinstance(value, bpy.types.ID)]:
        del namespace[name]
    namespace.pop("check_is_finished", None)


def _execute_code(
''')
ADVICE = """
  # Working Fast

  Variables and functions stay between `execute_blender_code` calls, so define helpers once. After opening a file or
  starting a new scene, get objects again from `bpy.data`, because the old ones are gone.

  For many equal objects, make one and link copies: `new = first.copy()`, then `collection.objects.link(new)`.
  `view_layer.objects` only knows objects that were linked through `bpy.data` after `bpy.context.view_layer.update()`.
  To cut many holes, join all cutters into one object and use one boolean. Use the solver 'MANIFOLD' if both meshes
  are closed. To apply several modifiers, use `bpy.ops.object.convert(target='MESH')` once.
  To bevel a flat face with many holes, put a Triangulate modifier before the Bevel: that can be 30 times faster.

  To start with an empty scene, use `bpy.ops.wm.read_homefile(use_empty=True)`.

  # Cloth

  `settings.mass` is for the cloth itself, not divided by its number of points: 0.15 is silk, 0.3 cotton, 1.0 denim.
  A much lighter cloth floats. Try settings on a coarse grid first, and simulate the fine one once.

  # Framing

  Before a final render, fit the camera to what it should show: collect the corners of `object.bound_box` in world
  space, spread them by 15% around their center, and set the location from
  `camera.camera_fit_coords(depsgraph, [number for corner in corners for number in corner])`. Look at a small render
  first.

  # Final Renders

  New scenes already have fast settings for final Cycles renders: the graphics card if there is one, and denoising.
  Keep them unless the user asks for other settings. More samples take longer and rarely look better.
  To use them, only set `scene.render.engine = "CYCLES"`. Blender has no window here, so there are no screenshots:
  render a picture to a file to see your work. To save a render where you want it, set `scene.render.filepath`
  and call `bpy.ops.render.render(write_still=True)`.
"""


# Saving the settings also saves this computer's graphics cards and asset folder. Users must not get those.
CLEAN_SETTINGS = """
import bpy
preferences = bpy.context.preferences
preferences.addons["cycles"].preferences.devices.clear()
libraries = preferences.filepaths.asset_libraries
while libraries:
    libraries.remove(libraries[0])
bpy.ops.wm.save_userpref()
"""
# Blender's own Python has `zstandard`, which the settings are packed with.
CHECK_SETTINGS = """
import sys, zstandard
data = open(sys.argv[1], "rb").read()
if data[:4] == bytes.fromhex("28b52ffd"):
    data = zstandard.ZstdDecompressor().decompressobj().decompress(data)
left = [word for word in (b"NVIDIA", b"Intel", b"AMD ", bytes(sys.argv[2], "utf-8")) if word in data]
sys.exit(f"The settings still have something of this computer: {left}" if left or b"user_default.mcp" not in data else 0)
"""


def run(*command, **kwargs):
    print(">", *command, flush=True)
    subprocess.run([str(c) for c in command], check=True, **kwargs)


def edit(path, old, new):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        sys.exit(f"{path} changed, so our edit doesn't fit any more. Look at it before you go on.")
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def main():
    installed, out = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    empty = [p for p in installed.rglob("*") if p.is_file() and p.stat().st_size < 200 and b"git-lfs" in p.read_bytes()]
    if empty:
        sys.exit(f"Git LFS placeholders instead of files, such as {empty[0]}. Run `git lfs pull` in the source and install again.")
    out.mkdir(parents=True)  # Stops if it's there already.
    top, source = out / NAME, out / "blender_mcp"
    shutil.copytree(installed, top / "blender")
    blender = top / "blender" / "blender.exe"
    version, = (p.parent.parent for p in (top / "blender").glob("*/python/bin"))
    python = version / "python" / "bin" / "python.exe"

    run("git", "clone", "-q", SERVER, source)
    run("git", "-C", source, "checkout", "-q", SERVER_COMMIT)
    edit(source / "mcp/blmcp/tools_helpers/blender_cli.py", *HANG)
    add_on_server = source / "addon/blender_mcp_addon/mcp_to_blender_server.py"
    edit(add_on_server, *KEEP_VARIABLES)
    edit(add_on_server, *KEPT_VARIABLES)
    prompts = source / "mcp/blmcp/data/prompts.yml"
    edit(prompts, "\n  # Scene & Data Structure\n", ADVICE + "\n  # Scene & Data Structure\n")

    # Blender's own Python runs the server, so users need no other one.
    run(sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", out / "wheels", source / "mcp")
    wheel, = (out / "wheels").glob("blender_mcp-*.whl")
    python_version = subprocess.run(
        [str(python), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
        check=True, capture_output=True, text=True).stdout.strip()
    run(sys.executable, "-m", "pip", "install", "-q", "--target", top / "mcp", "--python-version", python_version,
        "--only-binary=:all:", "-c", HERE / "constraints.txt", wheel)

    # A `portable` folder keeps this Blender's settings apart from any other Blender on the computer.
    portable = top / "blender" / "portable"
    (portable / "scripts" / "startup").mkdir(parents=True)
    shutil.copy(HERE / "agent_defaults.py", portable / "scripts" / "startup")
    env = {k: v for k, v in os.environ.items() if not k.startswith("BLENDER_")}
    run(blender, "-b", "--command", "extension", "build", "--source-dir", source / "addon/blender_mcp_addon",
        "--output-dir", out, env=env)
    addon, = out.glob("mcp-*.zip")
    run(blender, "-b", "--command", "extension", "install-file", "-r", "user_default", "-e", addon, env=env)

    run(blender, "-b", "--python-exit-code", "1", "--python-expr", CLEAN_SETTINGS, env=env)
    (portable / "config" / "userpref.blend1").unlink(missing_ok=True)
    run(python, "-c", CHECK_SETTINGS, portable / "config" / "userpref.blend", pathlib.Path.home())

    for name in ("agent.py", "setup.py", "setup.cmd", "README.txt"):
        shutil.copy(HERE / name, top)
    for cache in list(top.rglob("__pycache__")):
        shutil.rmtree(cache)
    print("zip", shutil.make_archive(str(out / NAME), "zip", out, NAME))


if __name__ == "__main__":
    main()
