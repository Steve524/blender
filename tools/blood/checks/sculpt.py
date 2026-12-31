# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Sculpt mode: every brush with many settings, mesh filters and color filters."""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.append(str(Path(__file__).parent))
from common import case, coords, editor, modifier, moved, primitive, read, require, set_all

BRUSHES = (
    'DRAW', 'INFLATE', 'CLAY', 'CREASE', 'BLOB', 'PINCH', 'GRAB', 'SMOOTH', 'PLANE', 'LAYER', 'DRAW_SHARP', 'THUMB',
    'ROTATE',
    'NUDGE', 'CLAY_THUMB', 'CLAY_STRIPS', 'ELASTIC_DEFORM', 'MASK', 'SNAKE_HOOK', 'MULTIPLANE_SCRAPE', 'TOPOLOGY')

# Brush settings. A few names stand for something else, see `brush_stroke`.
VARIANTS = {
    "plain": {}, "invert": {}, "mirror": {}, "mask": {}, "hide": {}, "shape": {}, "lock": {}, "texture": {},
    "automask": {}, "tube": dict(falloff_shape='PROJECTED'), "front": dict(use_frontface=True),
    "hard": dict(hardness=0.5),
    "square": dict(tip_roundness=0.3), "trim": dict(use_plane_trim=True, plane_trim=0.3),
    **{curve: dict(curve_distance_falloff_preset=curve)
       for curve in ('CUSTOM', 'SPHERE', 'ROOT', 'SHARP', 'LIN', 'POW4', 'INVSQUARE', 'CONSTANT', 'SMOOTHER')},
}
SPECIAL = {
    'ELASTIC_DEFORM': [dict(elastic_deform_type=kind) for kind in ('GRAB_BISCALE', 'GRAB_TRISCALE', 'SCALE', 'TWIST')],
    'SNAKE_HOOK': [dict(snake_hook_deform_type='ELASTIC', rake_factor=0.8), dict(crease_pinch_factor=0.8)],
    'TOPOLOGY': [dict(slide_deform_type=kind) for kind in ('PINCH', 'EXPAND')],
    'MULTIPLANE_SCRAPE': [dict(use_multiplane_scrape_dynamic=True), dict(multiplane_scrape_angle=-40)],
    'CLAY_STRIPS': [dict(plane_offset=0.1, tip_roundness=0), dict(plane_offset=-0.1, tip_roundness=1)],
    'PLANE': [dict(plane_depth=0)],
    'LAYER': [dict(use_persistent=True)],
}
SURFACES = ("mesh", "multires", "dyntopo")


def sculpt_object(surface, extra):
    bpy.ops.ed.undo_push()  # Sculpt mode needs a first undo step.
    obj = primitive("monkey")
    with editor('VIEW_3D'):
        bpy.ops.view3d.view_axis(type='FRONT')
        bpy.ops.view3d.view_selected()
    if surface == "multires":
        modifier(obj, 'MULTIRES')
        for _ in range(2):
            bpy.ops.object.multires_subdivide(modifier='MULTIRES')
    else:
        modifier(obj, 'SUBSURF', levels=2)
        bpy.ops.object.modifier_apply(modifier='SUBSURF')
    count = len(obj.data.vertices)
    if extra == "mirror":
        modifier(obj, 'MIRROR', use_clip=True, merge_threshold=0.05, use_axis=(True, True, False))
    elif extra == "shape":
        for name in ("basis", "key"):
            obj.shape_key_add(name=name)
        obj.active_shape_key_index = 1
        obj.active_shape_key.value = 1
    elif extra == "hide":
        obj.data.attributes.new(".hide_vert", 'BOOLEAN', 'POINT').data.foreach_set("value", np.arange(count) % 7 == 0)
    if extra == "face_sets":
        sets = obj.data.attributes.new(".sculpt_face_set", 'INT', 'FACE')
        sets.data.foreach_set("value", np.arange(len(sets.data)) % 3 + 1)
    if extra in {"mask", "hide"} and surface != "multires":
        mask = np.abs(np.sin(np.arange(count) * 0.37)).astype("f4")
        obj.data.attributes.new(".sculpt_mask", 'FLOAT', 'POINT').data.foreach_set("value", mask)
    bpy.ops.sculpt.sculptmode_toggle()
    if extra == "mask" and surface == "multires":
        bpy.ops.paint.mask_flood_fill(mode='VALUE', value=0.4)
    if surface == "dyntopo":
        bpy.ops.sculpt.dynamic_topology_toggle()
        # Collapsing edges gives a random order in C++.
        settings = bpy.context.scene.tool_settings.sculpt
        settings.detail_type_method, settings.detail_refine_method = 'MANUAL', 'SUBDIVIDE'
    return obj


def result_of(obj, surface):
    """Leaves sculpt mode. Applies the multires modifier, because its shape isn't in the mesh."""
    if bpy.context.mode == 'SCULPT':
        bpy.ops.sculpt.sculptmode_toggle()
    if surface == "multires":
        obj.modifiers['MULTIRES'].levels = 2
        return coords(obj)
    if obj.data.shape_keys:
        return read(obj.data.shape_keys.key_blocks[1].data, "co", 3)
    return read(obj.data.vertices, "co", 3)


BEFORE = {}


def before(surface):
    if surface not in BEFORE:
        BEFORE[surface] = result_of(sculpt_object(surface, None), surface)
        bpy.ops.wm.read_factory_settings(use_empty=True)
    return BEFORE[surface]


def stroke(mode, start, end):
    with editor('VIEW_3D'):
        region = bpy.context.region
        points = []
        for i in range(12):
            t = i / 11
            # Bent, because the rotate brush only follows changes of direction.
            place = [(a + (b - a) * t ** power) * size
                     for a, b, size, power in zip(start, end, (region.width, region.height), (1, 2))]
            points.append(dict(name="", is_start=i == 0, location=(0, 0, 0), mouse=place, mouse_event=place, size=90,
                               pressure=0.4 + 0.6 * t, time=i * 0.1, x_tilt=0, y_tilt=0))
        bpy.ops.sculpt.brush_stroke(stroke=points, override_location=True, mode=mode)


def brush_stroke(kind, surface, variant, settings, symmetry):
    old = before(surface)
    obj = sculpt_object(surface, variant)
    if kind == 'MASK' and surface == "multires" and variant != "mask":
        bpy.ops.paint.mask_flood_fill(mode='VALUE', value=0.2)
    brush = bpy.data.brushes.new("brush", mode='SCULPT')
    brush.asset_mark()
    bpy.ops.brush.asset_activate(asset_library_type='LOCAL', relative_asset_identifier="Brush/brush")
    sculpt = bpy.context.tool_settings.sculpt
    brush = sculpt.brush
    brush.sculpt_brush_type = kind
    set_all(brush, dict(size=180, strength=0.7, spacing=20, use_pressure_strength=True))
    brush.stroke_method = 'DOTS' if kind in {'GRAB', 'THUMB', 'ROTATE'} else 'SPACE'
    if kind == 'PLANE':
        brush.plane_height, brush.plane_depth = 0.6, 0.4
    elif kind == 'LAYER':
        brush.height = 0.2
    set_all(brush, settings)
    obj.use_mesh_mirror_x = symmetry
    if variant == "lock":
        sculpt.lock_x = sculpt.lock_z = True
    elif variant == "automask":
        automask = brush.mesh_automasking_settings
        automask.use_automasking_topology = automask.use_automasking_cavity = True
    elif variant == "texture":
        brush.texture = bpy.data.textures.new("clouds", 'CLOUDS')
    if settings.get("use_persistent") and surface != "dyntopo":
        with editor('VIEW_3D'):
            bpy.ops.sculpt.set_persistent_base()
    stroke('INVERT' if variant == "invert" else 'NORMAL', (0.45, 0.45), (0.6, 0.65))
    if variant == "plain":
        stroke('INVERT', (0.55, 0.5), (0.4, 0.6))
    if kind == 'MASK':  # A mask doesn't move anything itself, so inflate what it leaves free.
        with editor('VIEW_3D'):
            bpy.ops.sculpt.mask_filter(filter_type='SMOOTH', iterations=1)
            bpy.ops.sculpt.mesh_filter(type='INFLATE', strength=-0.3)
    result = result_of(obj, surface)
    require(np.isfinite(result).all(), "not finite")
    # Every brush, but not with every setting: a mask may protect what the smallest strokes touch.
    require(variant != "plain" or moved(old, result, 1e-4))
    return result


# All brushes with all settings would take half an hour. The settings run on the plain mesh,
# and every third one on the other surfaces. Each brush starts at another one.
for number, kind in enumerate(BRUSHES):
    for surface in SURFACES:
        variants = [*VARIANTS.items(), *((f"special_{i}", item) for i, item in enumerate(SPECIAL.get(kind, ())))]
        for index, (variant, settings) in enumerate(variants):
            if surface != "mesh" and (variant in {"shape", "hide"} or index and (index + number) % 3):
                continue
            case(f"{kind}_{surface}_{variant}", brush_stroke, kind, surface, variant, settings, index % 2 == 0)


def mesh_filter(kind, surface, extra, **settings):
    old = before(surface)
    obj = sculpt_object(surface, extra)
    with editor('VIEW_3D'):
        bpy.ops.sculpt.mesh_filter(**dict(type=kind, strength=0.6, iteration_count=2) | settings)
    result = result_of(obj, surface)
    require(moved(old, result, 1e-5))
    return result


# These ignore a negative strength.
POSITIVE = {'RELAX', 'SURFACE_SMOOTH', 'SHARPEN'}
for kind in ('SMOOTH', 'SCALE', 'INFLATE', 'SPHERE', 'RANDOM', 'RELAX', 'RELAX_FACE_SETS', 'SURFACE_SMOOTH', 'SHARPEN',
             'ENHANCE_DETAILS'):
    for surface in SURFACES:
        if kind == 'RELAX_FACE_SETS':
            case(f"filter_{kind}_{surface}", mesh_filter, kind, surface, "face_sets")
            continue
        case(f"filter_{kind}_{surface}", mesh_filter, kind, surface, None)
        case(f"filter_{kind}_{surface}_mask", mesh_filter, kind, surface, "mask",
             strength=0.4 if kind in POSITIVE else -0.4, orientation='WORLD',
             deform_axis={'Y', 'Z'})


def color_filter(kind, domain, data_type, strength):
    obj = primitive("monkey")
    bpy.ops.ed.undo_push()
    color = obj.data.color_attributes.new("color", data_type, domain)
    color.data.foreach_set("color", np.random.RandomState(1).rand(len(color.data) * 4).astype("f4"))
    old = read(color.data, "color", 4)
    obj.data.color_attributes.active_color = color
    bpy.ops.sculpt.sculptmode_toggle()
    with editor('VIEW_3D'):
        bpy.ops.sculpt.color_filter(type=kind, strength=strength, fill_color=(0.2, 0.9, 0.4))
    bpy.ops.sculpt.sculptmode_toggle()
    result = read(obj.data.color_attributes["color"].data, "color", 4)
    require(moved(old, result))
    return result


for kind in ('FILL', 'HUE', 'SATURATION', 'VALUE', 'BRIGHTNESS', 'CONTRAST', 'SMOOTH', 'RED', 'GREEN', 'BLUE'):
    for domain, data_type in (('POINT', 'BYTE_COLOR'), ('CORNER', 'FLOAT_COLOR')):
        case(f"color_{kind}_{domain}", color_filter, kind, domain, data_type, 0.4)
        if kind != 'FILL':
            case(f"color_{kind}_{domain}_negative", color_filter, kind, domain, data_type, -0.7)
