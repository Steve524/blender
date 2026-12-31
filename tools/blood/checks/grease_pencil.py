# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Grease Pencil: trimming, carving, erasing and drawing."""

import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

sys.path.append(str(Path(__file__).parent))
from common import add, add_camera, attributes, case, digest, editor, moved, render, require, set_all

uniform, choice = random.uniform, random.choice


def add_strokes():
    pencil = bpy.data.grease_pencils.new("pencil")
    obj = add(pencil)
    for fill in (False, True):
        material = bpy.data.materials.new("material")
        bpy.data.materials.create_gpencil_data(material)
        material.grease_pencil.show_fill = fill
        pencil.materials.append(material)
    for layer in range(random.randint(1, 2)):
        drawing = pencil.layers.new(f"layer{layer}").frames.new(1).drawing
        sizes = [choice((1, 2, random.randint(3, 60))) for _ in range(choice((1, 3, 8, 20)))]
        drawing.add_strokes(sizes)
        points = []
        for size in sizes:
            x, y, angle = uniform(-6, 6), uniform(-4, 4), uniform(0, 6)
            for _ in range(size):
                points += (x, y, 0)
                angle += uniform(-0.5, 0.5)
                x, y = x + 0.3 * math.cos(angle), y + 0.3 * math.sin(angle)
        drawing.attributes["position"].data.foreach_set("vector", points)
        for name, data_type, domain, value in (
                ("cyclic", 'BOOLEAN', 'CURVE', lambda: random.random() < 0.3),
                ("radius", 'FLOAT', 'POINT', lambda: uniform(0.01, 0.08)),
                ("opacity", 'FLOAT', 'POINT', lambda: uniform(0.3, 1)),
                ("material_index", 'INT', 'CURVE', lambda: choice((0, 1)))):
            attribute = drawing.attributes.get(name) or drawing.attributes.new(name, data_type, domain)
            count = len(sizes) if domain == 'CURVE' else sum(sizes)
            attribute.data.foreach_set("value", [value() for _ in range(count)])
    return obj


def strokes(obj):
    drawings = [frame.drawing for layer in obj.data.layers for frame in layer.frames]
    return [(attributes(drawing), [len(stroke.points) for stroke in drawing.strokes]) for drawing in drawings]


def use_tool(name, x, y, size):
    ops = bpy.ops.grease_pencil
    if name in {"trim", "carve"}:
        path = [(x + math.cos(i * 0.7) * uniform(0.7, 1.3) * size,
                 y + math.sin(i * 0.7) * uniform(0.7, 1.3) * size) for i in range(9)]
        func = ops.stroke_trim if name == "trim" else ops.stroke_carver
        func('EXEC_DEFAULT', path=[dict(name="", loc=place, time=i * 0.1) for i, place in enumerate(path)])
        return
    bpy.ops.brush.asset_activate(
        asset_library_type='ESSENTIALS',
        relative_asset_identifier=f"brushes/essentials_brushes-gp_draw.blend/Brush/Eraser {name.title()}")
    brush = bpy.context.tool_settings.gpencil_paint.brush
    brush.size, brush.strength = choice((60, 200)), uniform(0.3, 1)
    brush.gpencil_settings.use_keep_caps_eraser = choice((True, False))
    path = [(x + i * 9, y + i * uniform(-9, 9)) for i in range(random.randint(2, 12))]
    ops.brush_stroke('EXEC_DEFAULT', stroke=[dict(
        name="", location=(0, 0, 0), mouse=place, mouse_event=place, pressure=1, size=brush.size, x_tilt=0, y_tilt=0,
        time=i * 0.02, is_start=i == 0) for i, place in enumerate(path)])


def tool(name):
    result, changed = [], 0
    for _ in range(20):
        obj = add_strokes()
        before = digest(strokes(obj))
        with editor('VIEW_3D'):
            view = bpy.context.space_data.region_3d
            set_all(view, dict(view_perspective='ORTHO', view_matrix=Matrix.Translation((0, 0, -10)), view_distance=10))
            bpy.ops.object.mode_set(mode='PAINT_GREASE_PENCIL')
            width, height = bpy.context.region.width, bpy.context.region.height
            use_tool(name, uniform(0.3, 0.7) * width, uniform(0.3, 0.7) * height, height * 0.25)
            bpy.ops.object.mode_set(mode='OBJECT')
        result.append(strokes(obj))
        changed += digest(result[-1]) != before
        bpy.data.objects.remove(obj)
    require(changed > 5, f"only {changed} changed")
    return result


for name in ("trim", "carve", "hard", "soft", "stroke"):
    for index in range(4):
        case(f"{name}_{index}", tool, name)


def draw():
    """Needs a GPU."""
    add_camera((0, 0, 10), (0, 0, 0), type='ORTHO', ortho_scale=14)
    empty = render(240, 135, engine='BLENDER_WORKBENCH', film_transparent=True)
    result = []
    for _ in range(4):
        obj = add_strokes()
        result.append(render(240, 135))
        require(moved(empty, result[-1]))
        bpy.data.objects.remove(obj)
    return result


for index in range(4):
    case(f"draw_{index}", draw)
