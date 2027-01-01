# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Gives a new scene fast settings for final Cycles renders, when Blender runs without a window.

It uses the graphics card if there is one. A file that somebody saved keeps its own settings.
These are the settings from `AGENTS.md`.
"""

import bpy


def graphics_card():
    addon = bpy.context.preferences.addons.get("cycles")
    if addon is None:
        return None
    prefs = addon.preferences
    prefs.refresh_devices()
    kinds = {d.type for d in prefs.devices}
    kind = next((t for t in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL") if t in kinds), None)
    if kind:
        prefs.compute_device_type = kind
        for d in prefs.devices:
            d.use = d.type == kind
    return kind


@bpy.app.handlers.persistent
def set_defaults(*_args):
    kind = graphics_card()  # Also for saved files: it only says which card may be used.
    if bpy.data.filepath:
        return
    for scene in bpy.data.scenes:
        scene.render.use_persistent_data = True
        scene.cycles.device = "GPU" if kind else "CPU"
        scene.cycles.samples = 64 if kind else 16
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_use_gpu = bool(kind)


def register():
    if bpy.app.background:
        bpy.app.handlers.load_post.append(set_defaults)


def unregister():
    if set_defaults in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(set_defaults)
