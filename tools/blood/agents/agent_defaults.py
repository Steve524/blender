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


def set_denoiser(cycles, kind):
    """Cards from before NVIDIA's RTX can't run OpenImageDenoise, and the processor takes much longer for it."""
    import _cycles

    cards = [d for d in _cycles.available_devices(kind) if d.type == kind] if kind else []
    cycles.use_denoising = True
    if cards and not any(d.has_openimagedenoise for d in cards) and any(d.has_optix_denoiser for d in cards):
        cycles.denoiser = "OPTIX"
        return
    cycles.denoiser = "OPENIMAGEDENOISE"
    cycles.denoising_use_gpu = any(d.has_openimagedenoise for d in cards)
    if cards and not cycles.denoising_use_gpu:
        cycles.denoising_quality = "BALANCED"


@bpy.app.handlers.persistent
def set_defaults(*_args):
    kind = graphics_card()  # Also for saved files: it only says which card may be used.
    if bpy.data.filepath:
        return
    for scene in bpy.data.scenes:
        scene.render.use_persistent_data = True
        scene.cycles.device = "GPU" if kind else "CPU"
        scene.cycles.samples = 64 if kind else 16
        set_denoiser(scene.cycles, kind)


def register():
    if bpy.app.background:
        bpy.app.handlers.load_post.append(set_defaults)


def unregister():
    if set_defaults in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(set_defaults)
