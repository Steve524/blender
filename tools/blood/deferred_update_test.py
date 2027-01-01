#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks that leaving scene updates for later gives the same results as updating after every `bpy.ops` call.

    python tools/blood/deferred_update_test.py <blender> [first seed] [number of scripts]

It runs random scripts both ways. Everything they print must be the same, with one exception: if a script changes
something after a `bpy.ops` call and reads a result without an update, Blender returns the old one. Here it may also be
the new one, as after `view_layer.update()`.
"""

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT = Path(__file__).with_name("deferred_update_fuzz.py")
PART = 100


def run(blender: str, first: int, count: int, each_call: bool) -> list[str]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as settings:
        env = {**os.environ, "BLENDER_USER_RESOURCES": settings}
        env.pop("BLOODCLAY_UPDATE_EACH_CALL", None)
        if each_call:
            env["BLOODCLAY_UPDATE_EACH_CALL"] = "1"
        output = subprocess.run(
            [blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", SCRIPT, "--",
             str(first), str(count)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    if output.returncode:
        sys.exit(f"Blender stopped with code {output.returncode}:\n{output.stdout[-1500:]}{output.stderr[-1500:]}")
    return [line for line in output.stdout.splitlines() if line.startswith("FZ ")]


def compare(blender: str, first: int, count: int) -> tuple[int, int, list[str]]:
    each, later = run(blender, first, count, True), run(blender, first, count, False)
    wrong = [] if len(each) == len(later) else [f"{len(each)} lines became {len(later)}"]
    reads = newer = 0
    seed = mode = ""
    for i, (a, b) in enumerate(zip(each, later)):
        if a.startswith("FZ SEED"):
            seed = a
        if a in ("FZ A", "FZ B"):  # Read directly, and after an update.
            mode = a[-1]
            reads += mode == "A"
        elif a.startswith(("FZ SEED", "FZ final", "FZ end", "FZ error")):
            mode = ""
        if a == b:
            continue
        after = each[i + 1:i + 8]
        if mode == "A" and "FZ B" in after and b in after[after.index("FZ B"):]:
            newer += 1
        else:
            wrong.append(f"{seed}:\n    updated each time: {a[:300]}\n    updated later:     {b[:300]}")
    return reads, newer, wrong


def main() -> None:
    blender, first, count = sys.argv[1], int((sys.argv + [0, 0])[2] or 0), int((sys.argv + [0, 0, 0])[3] or 800)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda start: compare(blender, start, min(PART, first + count - start)),
                                range(first, first + count, PART)))
    wrong = [item for _, _, items in results for item in items]
    print(f"{count} scripts, {sum(r[0] for r in results)} reads, {sum(r[1] for r in results)} of them newer than in Blender, "
          f"{len(wrong)} wrong")
    print("\n".join(wrong[:10]))
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
