# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Grease Pencil: modifiers, trimming, carving, erasing and drawing."""

import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

sys.path.append(str(Path(__file__).parent))
from common import (
    add, add_camera, attributes, case, changed, editor, evaluated, modifier, moved, object_mode, render, require,
    require_curve_type, set_all)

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
    result, count = [], 0
    for _ in range(20):
        obj = add_strokes()
        before = strokes(obj)
        with editor('VIEW_3D'):
            view = bpy.context.space_data.region_3d
            set_all(view, dict(view_perspective='ORTHO', view_matrix=Matrix.Translation((0, 0, -10)), view_distance=10))
            bpy.ops.object.mode_set(mode='PAINT_GREASE_PENCIL')
            width, height = bpy.context.region.width, bpy.context.region.height
            use_tool(name, uniform(0.3, 0.7) * width, uniform(0.3, 0.7) * height, height * 0.25)
            bpy.ops.object.mode_set(mode='OBJECT')
        result.append(strokes(obj))
        count += changed(before, result[-1])
        bpy.data.objects.remove(obj)
    require(count > 5, f"only {count} changed")
    return result


for name in ("trim", "carve", "hard", "soft", "stroke"):
    for index in range(4):
        case(f"{name}_{index}", tool, name)


# --- Modifiers ---

STROKES = {"full": (5, 9, 7, 12, 4), "middle": (5, 9, 0, 7, 12, 4),
           "last": (5, 9, 7, 12, 4, 0)}  # Two have one without points.
BOTH = dict(color_mode='BOTH')
PART = dict(time_mode='PERCENTAGE', percentage_factor=0.6)
# Settings to try. `near` adds an object for the modifier to follow, and `cyclic` closes some strokes.
MODIFIERS = {
    'OPACITY': [dict(color_factor=0.5, **BOTH), dict(use_weight_as_factor=True, **BOTH),
                dict(color_mode='FILL', color_factor=0.3), dict(color_mode='HARDNESS', hardness_factor=0.6)],
    'TINT': [dict(factor=0.6, color=(0.9, 0.2, 0.1), **BOTH),
             dict(factor=0.6, color=(0.9, 0.2, 0.1), color_mode='FILL', use_weight_as_factor=True),
             dict(near=True, tint_mode='GRADIENT', radius=1.2, factor=0.8, **BOTH)],
    'COLOR': [dict(hue=0.8, saturation=1.4, value=0.7, **BOTH)],
    'THICKNESS': [dict(thickness_factor=1.8, use_custom_curve=True), dict(use_uniform_thickness=True, thickness=0.04)],
    'OFFSET': [dict(offset_mode='RANDOM', stroke_location=(0.3, 0.2, 0.1)),
               dict(offset_mode='LAYER', stroke_location=(0.3, 0, 0.2)),
               dict(offset_mode='MATERIAL', stroke_rotation=(0, 0.5, 0.2)),
               dict(offset_mode='STROKE', stroke_scale=(0.4, 0, 0.1))],
    'HOOK': [dict(near=True, falloff_radius=1.3, strength=0.7)],
    'NOISE': [dict(factor=0.5, factor_strength=0.6, factor_thickness=0.7, factor_uvs=0.8, noise_scale=0.4)],
    'VERTEX_WEIGHT_PROXIMITY': [dict(near=True, target_vertex_group="group", distance_end=1.5)],
    'VERTEX_WEIGHT_ANGLE': [dict(target_vertex_group="group", angle=0.6)],
    'TEXTURE': [dict(mode='STROKE', uv_offset=0.3, alignment_rotation=0.4), dict(mode='FILL', fill_rotation=0.7)],
    'ENVELOPE': [dict(mode='DEFORM', spread=3), dict(mode='SEGMENTS', spread=3), dict(mode='FILLS', spread=3, skip=1),
                 dict(cyclic=True, mode='DEFORM', spread=3)],
    'DASH': [dict(cyclic=cyclic, dash_offset=offset) for offset in (0, 2) for cyclic in (False, True)],
    'BUILD': [dict(mode='SEQUENTIAL', **PART), dict(mode='SEQUENTIAL', transition='FADE', **PART),
              dict(mode='SEQUENTIAL', time_mode='DRAWSPEED', speed_factor=1, speed_maxgap=0.3),
              dict(near=True, mode='SEQUENTIAL', **PART), dict(mode='CONCURRENT', **PART)],
    'TIME': [dict(mode='NORMAL', offset=3), dict(mode='REVERSE'), dict(mode='FIX', offset=5),
             dict(mode='PINGPONG', offset=4)],
}
NO_GROUP = {'BUILD', 'COLOR', 'DASH', 'TEXTURE', 'TIME'}  # Without a vertex group here.
# C++ itself crashes or gives random results for these: modifier, number of the settings, strokes, with a group.
UNSTABLE = {
    *((kind, index, "last", True) for kind, index in (
        ('OPACITY', 0), ('OPACITY', 1), ('OPACITY', 2), ('TINT', 0), ('TINT', 1), ('TINT', 2), ('ENVELOPE', 1),
        ('ENVELOPE', 2))),
    *((kind, index, "last", False) for kind, index in (
        ('ENVELOPE', 1), ('ENVELOPE', 2), ('DASH', 0), ('DASH', 1), ('BUILD', 4), ('TEXTURE', 0), ('TEXTURE', 1))),
    ('ENVELOPE', 3, "middle", False), ('ENVELOPE', 3, "middle", True), ('VERTEX_WEIGHT_ANGLE', 0, "middle", False),
    ('BUILD', 3, "last", False), ('BUILD', 4, "middle", False), ('TEXTURE', 0, "middle", False),
}


def fill_drawing(drawing, sizes, cyclic):
    count, total = len(sizes), sum(sizes)
    drawing.add_strokes([1] * (count - 1) + [total - count + 1])  # This can't add strokes without points.
    for index in range(count):
        drawing.curve_offsets[index].value = sum(sizes[:index])
    require([len(stroke.points) for stroke in drawing.strokes] == list(sizes), "wrong strokes")
    for name, data_type, domain, prop, value in (
            ("position", 'FLOAT_VECTOR', 'POINT', "vector", lambda _: uniform(-1, 1)),
            ("radius", 'FLOAT', 'POINT', "value", lambda _: uniform(0.01, 0.08)),
            ("opacity", 'FLOAT', 'POINT', "value", lambda _: uniform(0.3, 1)),
            ("vertex_color", 'FLOAT_COLOR', 'POINT', "color", lambda _: random.random()),
            ("delta_time", 'FLOAT', 'POINT', "value", lambda _: uniform(0, 0.5)),
            ("fill_color", 'FLOAT_COLOR', 'CURVE', "color", lambda _: random.random()),
            ("fill_opacity", 'FLOAT', 'CURVE', "value", lambda _: 0.5),
            ("init_time", 'FLOAT', 'CURVE', "value", lambda i: i * 0.7),
            ("cyclic", 'BOOLEAN', 'CURVE', "value", lambda i: cyclic and i % 2 == 0),
            ("material_index", 'INT', 'CURVE', "value", lambda i: i % 3),
            ("fill_id", 'INT', 'CURVE', "value", lambda i: i % 2 + 1)):
        attribute = drawing.attributes.get(name) or drawing.attributes.new(name, data_type, domain)
        width = {'FLOAT_VECTOR': 3, 'FLOAT_COLOR': 4}.get(data_type, 1)
        values = [value(i) for i in range((total if domain == 'POINT' else count) * width)]
        attribute.data.foreach_set(prop, values)
    drawing.tag_positions_changed()


def modified(kind, settings, sizes, use_group):
    settings = dict(settings)
    near, cyclic = settings.pop("near", False), settings.pop("cyclic", False)
    pencil = bpy.data.grease_pencils.new("pencil")
    obj = add(pencil, location=(0.1, 0.2, 0.3))
    obj.rotation_euler = (0.1, 0.2, 0.3)
    for index in range(3):
        material = bpy.data.materials.new("material")
        bpy.data.materials.create_gpencil_data(material)
        material.grease_pencil.color = (0.2 * index, 0.5, 0.9 - 0.3 * index, 1)
        pencil.materials.append(material)
    for name in ("first", "second"):
        layer = pencil.layers.new(name)
        for frame in (1, 4, 8) if kind == 'TIME' else (1,):
            fill_drawing(layer.frames.new(frame).drawing, sizes, cyclic)
    obj.vertex_groups.new(name="group")
    if use_group:
        modifier(obj, 'GREASE_PENCIL_VERTEX_WEIGHT_PROXIMITY', target_vertex_group="group", distance_start=0.1,
                 distance_end=1.4, minimum_weight=0, object=add(None, "weights", (0.3, -0.2, 0.1)))
    item = modifier(obj, f'GREASE_PENCIL_{kind}')
    if near:
        item.object = add(None, "near", (0.4, 0.3, 0.5))
        bpy.context.view_layer.update()
        item.object.location, item.object.rotation_euler = (0.7, 0.1, 0.4), (0.2, 0.5, 0)
    set_all(item, settings)
    if kind == 'DASH':
        set_all(item.segments[0], dict(dash=3, gap=2, radius=0.5))
    if 'WEIGHT' in kind:  # Weights only show up in what uses them.
        modifier(obj, 'GREASE_PENCIL_THICKNESS', use_weight_factor=True, vertex_group_name="group")
    elif use_group:
        item.vertex_group_name = "group"
    bpy.context.scene.frame_set(3)
    result = []
    for show in (False, True):
        item.show_viewport = show
        bpy.context.view_layer.update()
        drawings = [layer.current_frame().drawing for layer in evaluated(obj).data.layers]
        result.append([(attributes(drawing), [len(stroke.points) for stroke in drawing.strokes])
                       for drawing in drawings])
    require(changed(*result))
    return result[1]


for kind, variants in MODIFIERS.items():
    for index, settings in enumerate(variants):
        for shape, sizes in STROKES.items():
            for use_group in (False,) if kind in NO_GROUP else (False, True):
                if (kind, index, shape, use_group) not in UNSTABLE:
                    case(f"{kind}_{index}_{shape}{'_group' if use_group else ''}", modified, kind, settings, sizes,
                         use_group)


# --- Between keyframes, and other tools ---

def edited(tool, **settings):
    """The strokes before and after a tool that changes all of them."""
    obj = add_strokes()
    before = strokes(obj)
    bpy.ops.object.mode_set(mode='EDIT')
    with editor('VIEW_3D'):
        bpy.ops.grease_pencil.select_all(action='SELECT')
        getattr(bpy.ops.grease_pencil, tool)(**settings)
    object_mode()
    return before, strokes(obj)


def subdivided():
    before, after = edited("stroke_subdivide", number_cuts=3)
    sizes = [pair for (_, old), (_, new) in zip(before, after) for pair in zip(old, new)]
    require(all(new >= old + 3 * (old - 1) for old, new in sizes) and any(new > old for old, new in sizes))
    return after


def converted(kind):
    _, after = edited("set_curve_type", type=kind)
    for values, _ in after:
        require_curve_type(values, kind)
    return after


def interpolated(kind):
    """Fills in the frames between two drawings."""
    pencil = bpy.data.grease_pencils.new("pencil")
    obj = add(pencil)
    layer = pencil.layers.new("layer")
    for frame in (1, 10):
        sizes = [random.randint(2, 30) for _ in range(6)]
        fill_drawing(layer.frames.new(frame).drawing, sizes, frame == 10)
        bpy.context.scene.frame_set(frame)
        bpy.ops.object.mode_set(mode='EDIT')
        with editor('VIEW_3D'):
            bpy.ops.grease_pencil.select_all(action='SELECT')
            bpy.ops.grease_pencil.set_curve_type(type=kind)  # This also makes handles.
        object_mode()
    bpy.context.scene.frame_set(4)
    bpy.ops.object.mode_set(mode='EDIT')
    with editor('VIEW_3D'):
        bpy.ops.grease_pencil.interpolate_sequence(step=2, layers='ALL', type='SINE', smooth_factor=0.3, smooth_steps=2)
    object_mode()
    require(len(layer.frames) > 3, "no frames in between")
    result = strokes(obj)
    for values, _ in result:
        require_curve_type(values, kind)
    if kind != 'BEZIER':
        # C++ adds handles to these strokes too, but never fills them in, so they are random.
        for values, _ in result:
            for name in ("handle_left", "handle_right", "handle_type_left", "handle_type_right"):
                values.pop(name, None)
    return [frame.frame_number for frame in layer.frames], result


for kind in ('POLY', 'CATMULL_ROM', 'BEZIER'):
    case(f"interpolate_{kind}", interpolated, kind)
case("subdivide", subdivided)
for kind in ('CATMULL_ROM', 'BEZIER', 'NURBS'):
    case(f"curve_type_{kind}", converted, kind)
for index, settings in enumerate((dict(start_factor=0.3, end_factor=0.4),
                                  dict(mode='ABSOLUTE', start_length=0.2, end_length=0.3),
                                  dict(start_factor=0.5, use_curvature=True, point_density=40, segment_influence=0.5),
                                  dict(start_factor=-0.2, end_factor=-0.3))):
    case(f"length_{index}", modified, 'LENGTH', settings, STROKES["full"], False)


# --- Drawing ---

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
