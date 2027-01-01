<!--
Keep this document short & concise,
linking to external resources instead of including content in-line.
See 'release/text/readme.html' for the end user read-me.
-->

> [!IMPORTANT]
> Cloning from this [GitHub mirror](https://github.com/blender/blender) may cause Git LFS errors. To avoid this, use `GIT_LFS_SKIP_SMUDGE=1` when doing your initial clone.  
> See [the documentation](https://developer.blender.org/docs/handbook/contributing/using_git/clone_update/#github-mirror) for full instructions.

Bloodclay
=========

Bloodclay is a modified version of Blender for AI agents. They use it without a window, through
[our version](https://github.com/Steve524/bloodclay-mcp) of the official
[Blender MCP server](https://projects.blender.org/lab/blender_mcp). Parts of its math run in
[Blood](../blood/README.md) instead of C++, which makes the slow steps much faster. The server is written in
Blood too.

## How much faster

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../blood/numbers-dark.svg">
  <img src="../blood/numbers-light.svg" alt="Adding 1,000 objects: Bloodclay 0.1 s, Blender 13.8 s. Unwrapping a dense mesh: 2.2 s, 31.0 s. Cloth that also touches itself: 2.4 s, 12.6 s. Exporting a person as GLB: 6.5 s, 31.2 s. Automatic bone weights: 1.2 s, 5.1 s. Importing a big building as GLB: 3.2 s, 10.8 s. Five agent jobs, all together: 21.3 s, 38.4 s. Final renders of all five jobs: 4.8 s, 5.0 s." width="760">
</picture>

Most steps that agents wait on are 2 to 100 times as fast. Final renders take as long as before. Blender here is the
same version, built without Blood. [All numbers](../blood/numbers.md)

## Get it

- **Windows:** [download the test release](https://github.com/Steve524/bloodclay/releases), unzip it and run `setup.cmd`.
  The [notes inside](../tools/blood/agents/README.txt) say what to know first.
- **macOS and Linux:** not packaged yet. That comes later.

Bloodclay isn't made, supported or approved by the Blender Foundation. Blender is their trademark.

Everything below is from the original Blender.

Blender
=======

Blender is the free and open source 3D creation suite.
It supports the entirety of the 3D pipeline—modeling, rigging, animation, simulation, rendering, compositing,
motion tracking and video editing.

![Blender screenshot](https://code.blender.org/wp-content/uploads/2018/12/springrg.jpg "Blender screenshot")

Project Pages
-------------

- [Main Website](http://www.blender.org)
- [Reference Manual](https://docs.blender.org/manual/en/latest/index.html)
- [User Community](https://www.blender.org/community/)

Development
-----------

- [Build Instructions](https://developer.blender.org/docs/handbook/building_blender/)
- [Code Review & Bug Tracker](https://projects.blender.org)
- [Developer Forum](https://devtalk.blender.org)
- [Developer Documentation](https://developer.blender.org/docs/)


License
-------

Blender as a whole is licensed under the GNU General Public License, Version 3.
Individual files may have a different but compatible license.

See [blender.org/about/license](https://www.blender.org/about/license) for details.
