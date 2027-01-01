Bloodclay for Windows
=====================

Bloodclay is a modified version of Blender 5.4 Alpha for AI agents. Parts of its math run in Blood instead of C++,
which makes some work faster, above all cloth. Your AI agent uses it without a window, through a version of
the official Blender MCP server that is written in Blood too.

Start
-----
1. Unzip this folder where it can stay.
2. Double-click setup.cmd. It connects Claude Code and Codex, and shows the settings for other programs.
3. Restart your AI program and ask: "Make a coffee mug in Blender and show me a picture."

Good to know
------------
- Your agent can run any Python code through Blender, so it can also read, change and delete your files.
  Only use it with an agent that you trust. A virtual machine is safer.
- It keeps its own settings, and doesn't touch a normal Blender on this computer.
- It renders on NVIDIA cards, and on the processor if there is none. AMD and Intel cards aren't used.
- This is an alpha version. Keep copies of important .blend files.
- It isn't signed, so Windows may warn you or block it.
- macOS and Linux aren't packaged yet.

Bloodclay and Blender are free software under the GNU General Public License, version 3.
Source code: https://github.com/Steve524/bloodclay
MCP server: https://github.com/Steve524/bloodclay-mcp, made from https://projects.blender.org/lab/blender_mcp
Bloodclay isn't made, supported or approved by the Blender Foundation. Blender is their trademark.
