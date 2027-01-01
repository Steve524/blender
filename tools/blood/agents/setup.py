# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Connects this Blender to Claude Code and Codex if they are installed, and shows what other programs need."""

import json
import os
import shutil
import subprocess
import sys

NAME = "blender-agents"
COMMAND = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent.py")]
CLIENTS = {
    "Claude Code": ("claude", ["--scope", "user"]),
    "Codex": ("codex", []),
}


def main():
    # The first start takes longest, and some programs don't wait for it. So do it here, which also shows if it works.
    print("Starting Blender for the first time...", flush=True)
    if subprocess.run(COMMAND, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL).returncode != 0:
        sys.exit("It doesn't work on this computer, so nothing was connected.")

    for title, (program, scope) in CLIENTS.items():
        path = shutil.which(program)
        if not path:
            print(f"{title}: not installed, skipped.")
            continue
        # Remove our own old connection first, in case this folder moved. It fails if there is none, which is fine.
        subprocess.run([path, "mcp", "remove", *scope, NAME], capture_output=True)
        done = subprocess.run([path, "mcp", "add", *scope, NAME, "--", *COMMAND],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        said = (done.stderr or done.stdout).strip().splitlines()
        print(f"{title}: " + ("connected." if done.returncode == 0 else f"not changed. It said: {said[-1] if said else '?'}"))

    print("\nFor any other program that uses MCP servers, add this to its settings:\n")
    print(json.dumps({"mcpServers": {NAME: {"command": COMMAND[0], "args": COMMAND[1:]}}}, indent=2))
    print("\nThen restart your AI program, and ask it to make something in Blender.")
    print("If you move this folder, run this again.")


if __name__ == "__main__":
    main()
