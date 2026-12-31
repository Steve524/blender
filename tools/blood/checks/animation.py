# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Animation curves: inserting, moving, deleting and smoothing keyframes, and what the curves give in between."""

import random
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.append(str(Path(__file__).parent))
from common import add, case, changed, editor, read, require, set_all

uniform, choice = random.uniform, random.choice
HANDLES = ('FREE', 'ALIGNED', 'VECTOR', 'AUTO', 'AUTO_CLAMPED')


def add_curve(count=25, channels=1):
    """An animated object. Returns its curves, with keyframes that were inserted in a random order."""
    obj = add(None, "empty")
    action = bpy.data.actions.new("action")
    obj.animation_data_create().action = action
    curves = []
    for index in range(channels):
        curve = action.fcurve_ensure_for_datablock(obj, "location", index=index)
        for frame in random.sample(range(1, count * 4), count):
            curve.keyframe_points.insert(frame + choice((0, 0, 0.37)), uniform(-5, 5))
        curves.append(curve)
    return curves


def everything(curve):
    points = curve.keyframe_points
    return {
        "keys": [read(points, prop, 2) for prop in ("co", "handle_left", "handle_right")],
        "kinds": [(key.handle_left_type, key.handle_right_type, key.interpolation, key.type) for key in points],
        "selected": read(points, "select_control_point", 1, "?"),
        "samples": read(curve.sampled_points, "co", 2),
        "values": np.array([curve.evaluate(frame / 3) for frame in range(-60, 400)], "f4"),
    }


def edited(edit, count=25):
    """The curve after a change, which has to do something."""
    curve = add_curve(count)[0]
    before = everything(curve)
    edit(curve)
    after = everything(curve)
    require(changed(before, after))
    return after


def insert(option):
    """Inserts keys on top of others, between others and outside of them."""
    def edit(curve):
        for _ in range(20):
            curve.keyframe_points.insert(random.randint(-20, 120), uniform(-5, 5),
                                         options={option} if option else set())
    return edited(edit)


def remove(curve):
    points = curve.keyframe_points
    for _ in range(10):
        points.remove(points[random.randrange(len(points))])


def move_past(curve):
    """Moves keys past others and on top of them, then puts them in order again."""
    points = curve.keyframe_points
    for key in random.sample(list(points), 8):
        key.co = (choice(points).co.x + choice((0, 0.5)), uniform(-5, 5))
    points.sort()
    points.deduplicate()
    points.handles_recalc()


def handles(kind, smoothing, cyclic):
    def edit(curve):
        curve.auto_smoothing = smoothing
        for key in curve.keyframe_points:
            key.handle_left_type = kind or choice(HANDLES)
            key.handle_right_type = kind or choice(HANDLES)
        if cyclic:
            curve.modifiers.new('CYCLES')
        curve.keyframe_points[-1].co.y += 1
        curve.update()
    return edited(edit)


def interpolation(kind):
    result = []
    for easing in ('AUTO', 'EASE_IN', 'EASE_OUT', 'EASE_IN_OUT'):
        def edit(curve):
            curve.extrapolation = 'LINEAR'
            for key in curve.keyframe_points:
                set_all(key, dict(interpolation=kind, easing=easing, back=uniform(0, 3), amplitude=uniform(0, 3),
                                  period=uniform(0, 9)))
            curve.keyframe_points[0].co.y += 1
            curve.update()
        result.append(edited(edit))
    return result


def samples(curve):
    curve.convert_to_samples(5, 80)
    require(len(curve.sampled_points) == 75 or len(curve.sampled_points) == 76, "not sampled")


def samples_and_back(curve):
    samples(curve)
    curve.convert_to_keyframes(5, 80)


for option in ("", 'NEEDED', 'REPLACE', 'FAST'):
    case(f"insert_{option or 'plain'}", insert, option)
case("remove", edited, remove)
case("move_past", edited, move_past)
for kind in (*HANDLES, None):
    for smoothing in ('NONE', 'CONT_ACCEL'):
        for cyclic in (False, True):
            case(f"handles_{kind or 'MIXED'}_{smoothing}{'_cyclic' if cyclic else ''}", handles, kind, smoothing,
                 cyclic)
for item in bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items:
    case(f"interpolation_{item.identifier}", interpolation, item.identifier)
case("samples", edited, samples)
case("samples_and_back", edited, samples_and_back)


# --- Operators of the graph editor ---

HALF = dict(factor=0.5)
OPERATORS = {
    "smooth": [{}], "gaussian_smooth": [{}, dict(factor=0.6, sigma=1.5, filter_width=9)],
    "butterworth_smooth": [{}, dict(cutoff_frequency=6, filter_order=8, samples_per_frame=2, blend=0.7,
                                    blend_in_out=4)],
    "breakdown": [HALF, dict(factor=-0.7)], "blend_to_neighbor": [HALF, dict(factor=-0.7)],
    "blend_to_default": [HALF], "ease": [HALF, dict(factor=-0.7, sharpness=4)],
    "blend_offset": [HALF, dict(factor=-0.7)],
    "blend_to_ease": [HALF, dict(factor=-0.7)], "match_slope": [HALF, dict(factor=-0.7)],
    "shear": [HALF, dict(factor=-0.7, direction='FROM_RIGHT')], "scale_average": [HALF, dict(factor=1.6)],
    "scale_from_neighbor": [HALF, dict(factor=-0.7, anchor='RIGHT')], "time_offset": [dict(frame_offset=3.4)],
    "push_pull": [HALF, dict(factor=1.8)],
    "decimate": [dict(mode='RATIO', factor=0.4), dict(mode='ERROR', remove_error_margin=1.5)],
    "bake_keys": [{}], "clean": [dict(threshold=2)], "delete": [{}], "duplicate": [{}],
    "equalize_handles": [dict(side='BOTH', handle_length=3), dict(side='LEFT', flatten=True)],
    "extrapolation_type": [dict(type='MAKE_CYCLIC')], "mirror": [dict(type='XAXIS')],
    "snap": [dict(type='NEAREST_FRAME')],
}
NEED_NEIGHBORS = {"blend_offset", "match_slope", "delete"}  # Keys that aren't selected.
# Dragging. The last ones push keys past others, and onto them.
TRANSFORMS = {
    "translate": [dict(value=(0, 2, 0)), dict(value=(3, 0, 0)), dict(value=(17, 1, 0)), dict(value=(-40, 0, 0))],
    "resize": [dict(value=(0.3, 1.5, 1)), dict(value=(-1, 1, 1))],
}


def graph_editor(func, settings, all_selected):
    curves = add_curve(channels=2)
    before = [everything(curve) for curve in curves]
    for curve in curves:
        curve.select = True
        keys = curve.keyframe_points
        start = random.randrange(8, 14)
        for index, key in enumerate(keys):
            # Some keys in a row, and a single one.
            key.select_control_point = all_selected or start <= index < start + 7 or index == 3
            key.select_left_handle = key.select_right_handle = key.select_control_point
    with editor('GRAPH_EDITOR', 'FCURVES'):
        bpy.context.space_data.dopesheet.show_only_selected = False
        require(func(**settings) == {'FINISHED'}, "the operator did nothing")
    after = [everything(curve) for curve in curves]
    for data in before + after:
        del data["selected"]
    require(changed(before, after))
    return after


for group, operators in ((bpy.ops.graph, OPERATORS), (bpy.ops.transform, TRANSFORMS)):
    for name, variants in operators.items():
        for index, settings in enumerate(variants):
            for all_selected in (False,) if name in NEED_NEIGHBORS else (False, True):
                case(f"{name}_{index}{'_all' if all_selected else ''}", graph_editor, getattr(group, name), settings,
                     all_selected)
