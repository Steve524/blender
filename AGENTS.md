# AGENTS.md

## What this is

This is a fork of Blender where the heavy math runs in Blood instead of C++. Think of it as Blender with some of its engine parts swapped, one source file at a time. AI agents that create things with Blender are its first users.

The Blood code is in `blood/`, and its tools are in `tools/blood/`. Almost everything else is upstream Blender, unedited.

**Read [blood/README.md](blood/README.md) before you port a file, change a port, build with Blood or merge upstream.** It is the guide for all four.

## A note from Steven

I like ambitious ideas, simple systems, and software that feels obvious. Do not preserve complexity just because it already exists. Do not introduce machinery because it looks architecturally impressive. Understand the real constraint, then fight for the smallest model that makes the correct behavior unsurprising.

Channel both "measure twice, cut once" and "yagni". Fight scope creep. Try to honor the dev's intent in both a minimal and realistic fashion.

The rest of this document is meant to help you navigate the codebase and make changes effectively. Think of these instructions less as "hard rules", more as "good defaults". The developer's preferences should be able to override anything here.

Of note: Most contributions will come from T3 Code, often controlled remotely, with several agents sharing one computer. This means you should be careful about accessing data, stopping builds or Blender processes you didn't start, and other things that may damage the T3 Code session or another agent's work.

## Never compromise on

1. **Same results as C++.** A port gives exactly the same output wherever C++ has a defined one. Faster but different is a bug. Steven allowed two exceptions (see `blood/README.md`): automatic bone weights may differ by up to 0.000001, and more where C++ itself is wrong. Unwrapped UVs of dense islands may differ in the last digits, but not visibly (0.00001 of the image). On messy meshes the packing after it may then put an island somewhere else, as C++ does when a vertex moves by the last digit.
2. **Easy upstream syncs.** Leave upstream files unedited, so merges stay clean. The few files with a Blood build hook are listed in `blood/README.md`. If a port seems to need another upstream edit, stop and ask.
3. **Ports earn their place on speed.** In code that runs often, a port may be at most 5% slower than optimized C++. Fix a slow port before dropping it, up to 5 tries, where each try changes the code and times it again. Until it passes, the C++ stays in.

## What to port

Finish the planned heavy math files first. After that, port what agents wait on when they create things, slowest measured step first. Porting all of Blender is not the goal, so ask before widening the plan.

## Glossary

- **upstream**: the original `blender/blender`. We pull from it and never push to it.
- **port**: a `.blood` file that replaces one upstream source file.
- **shim**: the `.shim.cc` beside a port. It gives C++ callers the same functions as before and calls Blood.
- **stamp**: the `port-of` line in a port, naming the exact upstream version it was written from.
- **stale**: a port whose upstream file changed after its stamp.
- **trap**: Blood refusing a bad call. It returns zero to C++ instead of crashing, so it is easy to miss.
- **slice**: one batch of ports that is reviewed, tested and merged together.

## Commands

Run these from the top folder. Building and comparing with C++ are in `blood/README.md`.

- What is ported: `python tools/blood/port.py status`
- What is out of date: `python tools/blood/port.py stale`
- Quick check of Blood code: `blood check`, inside `blood/`
- Build only the Blood library: `ninja -C <build folder> blender_blood_build`

## Render settings for agents

For a final Cycles render from a script, run this first. It picks the graphics card, because Cycles otherwise uses the processor without saying so. On our 8 test scenes this took 33 s instead of 117 s and looked the same.

```python
import bpy

scene = bpy.context.scene
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.refresh_devices()
kind = next((d.type for t in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL") for d in prefs.devices if d.type == t), None)
if kind:
    prefs.compute_device_type = kind
    for d in prefs.devices:
        d.use = d.type == kind

scene.render.engine = "CYCLES"
scene.render.use_persistent_data = True  # Later renders in the same session start faster.
scene.cycles.device = "GPU" if kind else "CPU"
scene.cycles.samples = 64 if kind else 16  # 16 is softer, and smears hair.
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.cycles.denoising_use_gpu = bool(kind)
print("Rendering on", kind or "the processor")
```

If the user asks for other settings, theirs win.

## Hit every surface

Before calling a port done, walk this list and say which entries applied:

- **Real Blender.** Run the feature with Blood on and off, and confirm that the script really reached your code. Unit tests alone once missed that IK did nothing.
- **Edge inputs.** Empty and null input, output that overlaps input, one-element and closed shapes, and broken numbers.
- **Traps.** Check that Blood refused no calls.
- **Other systems.** Windows is tested most. Say so if you didn't build on Linux.
- **Stamps.** `port.py stale` reports 0. Each upstream file you copied a constant, type or helper from has a `port-uses` line.

## Pull requests

- Send PRs to `main` on `Steve524/bloodclay`, and name that repo in every `gh` command, because `gh` can pick upstream.
- Land a slice as one PR: review first, fix, then one full test run on the exact code that will merge.
- Merge with a merge commit. A squash breaks the history that upstream syncs rely on.

## Ways to hurt yourself here

All of these have happened.

1. **Timing against slow C++.** The `blender_lite.cmake` config leaves debug checks on, which made C++ look up to 6x slower. Time against a build with `-DWITH_ASSERT_RELEASE=OFF`.
2. **Timing on a busy computer.** Builds, tests and even wide file searches by other agents spoil the numbers. Check what is running first, and repeat runs that vary.
3. **Comparing Blood with itself.** A build step failed quietly and the old program was tested instead. Stop at the first build error, and confirm that one build has Blood on and the other has it off.
4. **Handing Blood leftover memory.** One uninitialized struct in a shim made Blood trap, and the feature silently did nothing. Zero every struct before you pass it.
5. **Blaming the port for random C++.** Some Blender results change between runs. Compare C++ with itself before you call a difference a bug.
6. **Deleting a build another agent uses.** Give each agent its own build folder, and ask before you remove one you didn't make.
