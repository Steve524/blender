#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tracks which upstream files are ported to Blood, and which ports are out of date.

A port names the upstream file and the exact version it was written from:

    // port-of: source/blender/blenlib/intern/astar.cc@<git blob id>

A port that also copies a few things from another upstream file, such as constants or helpers,
names that file with `port-uses:` instead. It is checked for changes, but not counted as ported.

Commands:
    status [PATH]   How much is ported, by folder.
    stale           Ports whose upstream file changed, and the checks for them. Exits with 1 if there are any.
    diff PORT       What upstream changed since PORT was written.
    stamp PORT...   Record that PORT now matches the current upstream file.
"""

import argparse
import functools
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAMP = re.compile(r"^// (port-of|port-uses): (\S+)@([0-9a-f]{40})$", re.M)
CODE = {
    ".c", ".cc", ".cpp", ".cl", ".cu", ".glsl", ".h", ".hh", ".hpp", ".inl",
    ".metal", ".mm", ".msl", ".bsl", ".osl", ".py",
}
SKIP = ("blood/", "tools/blood/")
# Upstream files that have a few lines of ours, which swap in the ports.
HOOKS = (
    "CMakeLists.txt", "build_files/cmake/macros.cmake", "intern/cycles/cmake/macros.cmake",
    "extern/audaspace/CMakeLists.txt",
)

# The checks in `tools/blood/checks/` that use the ports whose path starts like this. The first match counts.
# `tests` are the C++ tests. Ports that match nothing need all checks: they are used everywhere, or no check is
# known to use them.
CHECKS = (
    ("extern/audaspace", "sound"),
    ("extern/bullet2", "simulation mesh"),
    ("extern/curve_fit_nd", "deform"),
    ("extern/mantaflow", "simulation"),
    ("extern/quadriflow", "mesh"),
    ("intern/cycles", "cycles tests"),
    ("intern/dualcon", "mesh"),
    ("intern/iksolver", "deform"),
    ("intern/itasc", "deform"),
    ("intern/libmv", "tracking tests"),
    ("intern/sky", "cycles"),
    ("source/blender/blenkernel/bezt", "animation deform"),
    ("source/blender/blenkernel/intern/annotations", "all"),
    ("source/blender/blenkernel/intern/collision", "simulation"),
    ("source/blender/blenkernel/intern/curve_mapping", "compositor sculpt sequencer simulation sound"),
    ("source/blender/blenkernel/intern/curve_poly", "grease_pencil"),
    ("source/blender/blenkernel/intern/curve_to_mesh", "geometry_nodes deform tests"),
    ("source/blender/blenkernel/intern/curve.", "deform compositor tests"),
    ("source/blender/blenkernel/intern/curve", "deform tests"),
    ("source/blender/blenkernel/intern/dynamicpaint", "simulation"),
    ("source/blender/blenkernel/intern/fcurve", "animation tests"),
    ("source/blender/blenkernel/intern/image_gen", "misc"),
    ("source/blender/blenkernel/intern/mask", "compositor"),
    ("source/blender/blenkernel/intern/mball", "misc"),
    ("source/blender/blenkernel/intern/mesh_mapping", "mesh files simulation tests"),
    ("source/blender/blenkernel/intern/mesh", "mesh geometry_nodes files tests"),
    ("source/blender/blenkernel/intern/multires", "mesh"),
    ("source/blender/blenkernel/intern/ocean", "mesh"),
    ("source/blender/blenkernel/intern/particle", "simulation"),
    ("source/blender/blenkernel/intern/path_templates", "text tests"),
    ("source/blender/blenkernel/intern/pbvh_pixels", "all"),
    ("source/blender/blenkernel/intern/pbvh_uv", "all"),
    ("source/blender/blenkernel/intern/pbvh", "sculpt mesh"),
    ("source/blender/blenkernel/intern/softbody", "simulation"),
    ("source/blender/blenkernel/intern/subdiv", "mesh sculpt"),
    ("source/blender/blenkernel/intern/unit", "text tests"),
    ("source/blender/blenkernel/intern/vfont", "text tests"),
    ("source/blender/blenkernel/kelvinlet", "sculpt"),
    ("source/blender/blenkernel", "deform simulation mesh tests"),
    ("source/blender/blentranslation", "text"),
    ("source/blender/bmesh", "mesh"),
    ("source/blender/compositor", "compositor"),
    ("source/blender/draw/intern/draw_cache_impl_grease_pencil", "grease_pencil"),
    ("source/blender/editors/animation", "animation"),
    ("source/blender/editors/curves", "deform"),
    ("source/blender/editors/grease_pencil", "grease_pencil"),
    ("source/blender/editors/object", "mesh"),
    ("source/blender/editors/sculpt_paint/grease_pencil", "grease_pencil"),
    ("source/blender/editors/sculpt_paint", "sculpt"),
    ("source/blender/editors/space_text", "text"),
    ("source/blender/editors/transform", "mesh animation"),
    ("source/blender/editors/uvedit", "mesh"),
    ("source/blender/freestyle", "mesh"),
    ("source/blender/geometry/intern/add_curves", "all"),
    ("source/blender/geometry/intern/extend_curves", "grease_pencil"),
    ("source/blender/geometry/intern/interpolate_curves", "geometry_nodes grease_pencil tests"),
    ("source/blender/geometry/intern/mesh_primitive_cylinder", "geometry_nodes simulation"),
    ("source/blender/geometry/intern/smooth_curves", "grease_pencil"),
    ("source/blender/geometry", "geometry_nodes mesh tests"),
    ("source/blender/gpu/shader_tool", "grease_pencil tests"),
    ("source/blender/imbuf/intern/conversion", "misc sequencer files mesh tests"),
    ("source/blender/imbuf/intern/filter", "files sequencer mesh tests"),
    ("source/blender/imbuf", "misc sequencer files tests"),
    ("source/blender/io", "files tests"),
    ("source/blender/modifiers/intern/MOD_grease_pencil", "grease_pencil"),
    ("source/blender/modifiers/intern/mod_grease_pencil", "grease_pencil"),
    ("source/blender/modifiers/intern/mod_math", "grease_pencil mesh deform"),
    ("source/blender/modifiers/intern/mod_shim", "grease_pencil mesh deform"),
    ("source/blender/modifiers/intern/MOD_correctivesmooth", "deform"),
    ("source/blender/modifiers/intern/MOD_normal_edit", "mesh tests"),
    ("source/blender/modifiers", "mesh"),
    ("source/blender/nodes/composite", "compositor"),
    ("source/blender/nodes/geometry", "geometry_nodes"),
    ("source/blender/render", "mesh"),
    ("source/blender/sequencer", "sequencer"),
    ("source/blender/simulation", "simulation"),
)


def git(*args: str) -> str:
    return subprocess.run(
        ("git", *args), cwd=ROOT, check=True, stdout=subprocess.PIPE, encoding="utf-8",
    ).stdout


def upstream_blobs() -> dict[str, str]:
    """Every source file git tracks, with its blob id. Includes a merge that isn't committed yet."""
    blobs = {}
    for line in git("ls-files", "-s", "-z").split("\0"):
        if line:
            meta, path = line.split("\t", 1)
            if Path(path).suffix in CODE and not path.startswith(SKIP):
                blobs[path] = meta.split()[1]
    return blobs


@functools.cache
def stamps() -> list[tuple[Path, str, str, str]]:
    """Every (port, kind, upstream path, blob id) stamp under `blood/`."""
    return [
        (port, kind, path, blob)
        for port in sorted((ROOT / "blood").rglob("*.blood"))
        for kind, path, blob in STAMP.findall(port.read_text(encoding="utf-8"))
    ]


def checks_for(path: str) -> set[str]:
    """The checks to run after a change to a file: a port, a file beside it, an upstream file or a check."""
    if path in HOOKS:
        return {"all"}
    if path.startswith("tools/blood/checks/") and path.endswith(".py") and not path.endswith("/common.py"):
        return {Path(path).stem}
    # An upstream file needs the checks of each port that copies from it.
    ports = {port.relative_to(ROOT).as_posix() for port, _, upstream, _ in stamps() if upstream == path}
    return {name for item in ports or {path} for name in next(
        (checks for prefix, checks in CHECKS if item.removeprefix("blood/").startswith(prefix)), "all").split()}


def line_count(path: str) -> int:
    return (ROOT / path).read_bytes().count(b"\n")


def cmd_status(args: argparse.Namespace) -> int:
    done = {path for _, kind, path, _ in stamps() if kind == "port-of"}
    files, lines, files_done, lines_done = Counter(), Counter(), Counter(), Counter()
    for path in upstream_blobs():
        if not path.startswith(args.path):
            continue
        parts = path.split("/")
        depth = 3 if parts[0] == "source" else 2
        count = line_count(path)
        for key in ("/".join(parts[:-1][:depth]) or ".", "TOTAL"):
            files[key] += 1
            lines[key] += count
            if path in done:
                files_done[key] += 1
                lines_done[key] += count
    for key, total in sorted(lines.items(), key=lambda kv: (kv[0] == "TOTAL", kv[1])):
        percent = 100 * lines_done[key] / total if total else 0
        print(f"{percent:6.2f}%  {lines_done[key]:>8}/{total:<8} lines"
              f"  {files_done[key]:>5}/{files[key]:<5} files  {key}")
    return 0


def unstamped() -> list[Path]:
    """Ports with a missing or misspelled stamp, which `stale` could not check."""
    ports_of = {(port, path) for port, kind, path, _ in stamps() if kind == "port-of"}
    bad = []
    for shim in sorted((ROOT / "blood").rglob("*.shim.cc")):
        name = shim.name.removesuffix(".shim.cc")
        port = shim.with_name(name + ".blood")
        prefix = shim.with_name(name).relative_to(ROOT / "blood").as_posix() + "."
        if not any(p == port and path.startswith(prefix) for p, path in ports_of):
            bad.append(port)
    for port in sorted((ROOT / "blood").rglob("*.blood")):
        text = port.read_text(encoding="utf-8")
        if len(re.findall(r"^// *port-", text, re.M)) != len(STAMP.findall(text)):
            bad.append(port)
    return bad


def cmd_stale(_args: argparse.Namespace) -> int:
    blobs = upstream_blobs()
    stale = [(port, path) for port, _, path, blob in stamps() if blobs.get(path) != blob]
    for port, path in stale:
        what = "changed" if path in blobs else "deleted or renamed"
        name = port.relative_to(ROOT).as_posix()
        print(f"{name}: {path} {what}\n    checks: {' '.join(sorted(checks_for(name)))}")
    bad = unstamped()
    for port in bad:
        print(f"{port.relative_to(ROOT).as_posix()}: missing or misspelled port-of line")
    print(f"{len(stale)} stale")
    return 1 if stale or bad else 0


def cmd_diff(args: argparse.Namespace) -> int:
    for _, path, blob in STAMP.findall(args.port.read_text(encoding="utf-8")):
        print(git("diff", blob, f":{path}"), end="")
    return 0


def cmd_stamp(args: argparse.Namespace) -> int:
    blobs = upstream_blobs()
    for port in args.ports:
        text = port.read_text(encoding="utf-8")
        text, count = STAMP.subn(lambda m: f"// {m[1]}: {m[2]}@{blobs[m[2]]}", text)
        if not count:
            print(f"{port}: no port-of line", file=sys.stderr)
            return 1
        port.write_text(text, encoding="utf-8", newline="\n")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows can't print every character of a diff otherwise.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("status")
    p.add_argument("path", nargs="?", default="")
    p.set_defaults(run=cmd_status)
    sub.add_parser("stale").set_defaults(run=cmd_stale)
    p = sub.add_parser("diff")
    p.add_argument("port", type=Path)
    p.set_defaults(run=cmd_diff)
    p = sub.add_parser("stamp")
    p.add_argument("ports", nargs="+", type=Path)
    p.set_defaults(run=cmd_stamp)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
